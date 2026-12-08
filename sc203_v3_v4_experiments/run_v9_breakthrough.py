"""V9 Breakthrough Runner (Iteration 2):
- Pure pooled q50/q90 calibration (cal_alpha=0.0, fixing finite-sample spatial quantile noise)
- Compact Coreset/Farthest-Point + K-Means K=512 INT4 Context k-NN (ctx_dims=32, 2x clusters, -31 KiB)
- Free dual-depth DINOv3 @ 896: b[5..9] for S_minor residual + b[8,9,11] for Semantic Context k-NN & GlobalHead
- Shift-Tolerant 14x14 (3x3-window) Positional Prototype Head with Hinged Excess relu(z_pos - tau) & normal R^2_shift gate
- Proper Gaussian blur (k_size=9, sigma=2.0) + Shrinkage Minor Whitening
Strictly normal-only (`build` + `calibration`), raw uncompressed SC3B <= 256 KiB.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from sc203_bplus.features import build_transform
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    quantize_pack_int4_columns,
    select_basis,
    serialize_class_bank,
    unpack_dequant_int4_columns,
)

from exp_codecs_and_v4 import (
    allocate_columns_weighted,
    build_left_dct_hessian,
    load_offline_dinov2_b14,
    quantize_int4_gptq,
)
from run_v6_dual import (
    DEV27,
    ENC_V2_PATH,
    ENC_V3_PATH,
    MVTEC_RAW,
    VISA_RAW,
    load_offline_dinov3_b16,
    write_csv,
)
from run_v7_breakthrough import (
    PILOT10,
    _compute_scale_mult,
    _compute_whiten_weights,
)
from run_v8_unified import (
    fit_global_head_int4,
    multi_quantile_map_score,
)

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def extract_v9_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract L2-normalized (v2_392, v2_784, v3_896_mid, v3_896_sem) + (deep_desc, early_desc)."""
    tf392 = build_transform(392, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v2_784, out_v3_mid, out_v3_sem = [], [], [], []
    out_deep, out_early = [], []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            items = list(pool.map(_load, chunk))

            b392 = torch.stack([x[0] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_0 = enc_v2.forward_intermediates(
                b392,
                indices=[1, 3, 5, 6, 7, 8, 9],
                norm=False,
                stop_early=True,
                output_fmt="NLC",
                intermediates_only=True,
                return_prefix_tokens=True,
            )
            early_tok = 0.5 * (lv2_0[0][0].float() + lv2_0[1][0].float())
            deep_tok = sum(t[0].float() for t in lv2_0[2:]) / 5.0
            deep_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in lv2_0[2:]) / 5.0
            out_deep.append(
                torch.cat([F.normalize(deep_pref, dim=-1), F.normalize(deep_tok.mean(1), dim=-1)], dim=-1).half().cpu()
            )
            out_early.append(
                torch.cat([F.normalize(early_tok.mean(1), dim=-1), F.normalize(early_tok.std(1), dim=-1)], dim=-1).half().cpu()
            )
            out_v2_392.append(F.normalize(deep_tok, dim=-1).half().cpu())
            del b392, lv2_0, early_tok, deep_tok, deep_pref

            b784 = torch.stack([x[1] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_1 = enc_v2.forward_intermediates(
                b784, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_784.append(F.normalize(sum(t.float() for t in lv2_1) / 5.0, dim=-1).half().cpu())
            del b784, lv2_1

            b896_full = torch.stack([x[2] for x in items], dim=0)
            sub_bs = min(2, len(items)) if b896_full.shape[0] > 2 else b896_full.shape[0]
            mid_chunks, sem_chunks = [], []
            try:
                b896 = b896_full.to(device=device, dtype=torch.float16, non_blocking=True)
                lv3 = enc_v3.forward_intermediates(
                    b896, indices=[5, 6, 7, 8, 9, 11], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                f_mid = sum(t.float() for t in lv3[:5]) / 5.0
                f_sem = (lv3[3].float() + lv3[4].float() + lv3[5].float()) / 3.0  # blocks 8, 9, 11
                mid_chunks.append(F.normalize(f_mid, dim=-1).half().cpu())
                sem_chunks.append(F.normalize(f_sem, dim=-1).half().cpu())
                del b896, lv3, f_mid, f_sem
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for s0 in range(0, b896_full.shape[0], sub_bs):
                    b896 = b896_full[s0 : s0 + sub_bs].to(device=device, dtype=torch.float16, non_blocking=True)
                    lv3 = enc_v3.forward_intermediates(
                        b896, indices=[5, 6, 7, 8, 9, 11], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                    )
                    f_mid = sum(t.float() for t in lv3[:5]) / 5.0
                    f_sem = (lv3[3].float() + lv3[4].float() + lv3[5].float()) / 3.0
                    mid_chunks.append(F.normalize(f_mid, dim=-1).half().cpu())
                    sem_chunks.append(F.normalize(f_sem, dim=-1).half().cpu())
                    del b896, lv3, f_mid, f_sem
            out_v3_mid.append(torch.cat(mid_chunks, dim=0) if len(mid_chunks) > 1 else mid_chunks[0])
            out_v3_sem.append(torch.cat(sem_chunks, dim=0) if len(sem_chunks) > 1 else sem_chunks[0])

    return {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_896_mid": torch.cat(out_v3_mid, dim=0),
        "v3_896_sem": torch.cat(out_v3_sem, dim=0),
        "deep_desc": torch.cat(out_deep, dim=0),
        "early_desc": torch.cat(out_early, dim=0),
    }


def quantize_pack_int4_rows(mat: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Quantize (K, C) matrix (C even) to packed INT4 (K, C//2) uint8 + per-dim FP16 scales (C,)."""
    # Reuse quantize_pack_int4_columns on mat.T (C, K) -> packed (C//2, K) uint8, scales (K,)
    # Wait: per-dimension scaling is cleaner on mat (K, C) -> transpose to (C, K), wait:
    # Let's pack along C directly using per-dim scales (C,)!
    k, c = mat.shape
    assert c % 2 == 0
    sc = (mat.abs().amax(dim=0) / 7.0).clamp_min(1e-7)  # (C,)
    q = (mat / sc.unsqueeze(0)).round().clamp(-7, 7).to(torch.int16) + 8  # [1..15]
    lo = q[:, 0::2].to(torch.uint8)
    hi = q[:, 1::2].to(torch.uint8)
    packed = ((hi << 4) | lo).contiguous()
    return np.ascontiguousarray(packed.cpu().numpy()), np.ascontiguousarray(sc.cpu().numpy().astype(np.float16))


def unpack_dequant_int4_rows(packed_np: np.ndarray, sc_np: np.ndarray, device: torch.device) -> torch.Tensor:
    pk = torch.as_tensor(packed_np, device=device, dtype=torch.uint8)
    sc = torch.as_tensor(sc_np, device=device, dtype=torch.float32)
    lo = (pk & 0x0F).to(torch.int16) - 8
    hi = ((pk >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.empty((pk.shape[0], pk.shape[1] * 2), device=device, dtype=torch.float32)
    out[:, 0::2] = lo.float()
    out[:, 1::2] = hi.float()
    return out * sc.unsqueeze(0)


@torch.no_grad()
def farthest_point_coreset_kmeans(z_all: torch.Tensor, n_centers: int, device: torch.device) -> torch.Tensor:
    """Fast Greedy Farthest-Point (PatchCore-style) initialization + 8 K-Means Lloyd steps on GPU."""
    n = len(z_all)
    k_eff = min(n_centers, n)
    # Run greedy farthest-point on deterministic pool of up to 24,000 points for speed (~40 ms on GPU)
    pool_n = min(n, 24_000)
    rng = torch.Generator(device=device).manual_seed(0)
    pool = z_all[torch.randperm(n, generator=rng, device=device)[:pool_n]]

    centers = torch.empty((k_eff, z_all.shape[1]), device=device, dtype=z_all.dtype)
    # Start from point closest to mean (deterministic)
    mean_pt = pool.mean(dim=0, keepdim=True)
    first_idx = int((pool - mean_pt).square().sum(dim=1).argmin().item())
    centers[0] = pool[first_idx]
    min_d2 = (pool - centers[0:1]).square().sum(dim=1)

    for i in range(1, k_eff):
        nxt = int(min_d2.argmax().item())
        centers[i] = pool[nxt]
        d2_new = (pool - centers[i : i + 1]).square().sum(dim=1)
        min_d2 = torch.minimum(min_d2, d2_new)

    # 8 Lloyd refinement steps over full z_all (up to 120k points)
    for _ in range(8):
        sums = torch.zeros_like(centers)
        counts = centers.new_zeros((k_eff, 1))
        for blk in z_all.split(4096):
            ids = torch.cdist(blk, centers).argmin(dim=1)
            oh = F.one_hot(ids, k_eff).to(z_all.dtype)
            sums += oh.T @ blk
            counts += oh.sum(dim=0).unsqueeze(1)
        centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)
    return centers


@torch.no_grad()
def fit_coreset_context_channel(
    sp_ctx: PCASpectrum,
    build_tokens: torch.Tensor,
    *,
    ctx_dims: int = 32,
    n_centers: int = 512,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fit Left-DCT INT4 top-subspace context basis + Farthest-Point K=512 INT4 prototype centers."""
    dim = sp_ctx.dim
    c = min(ctx_dims, dim)
    top_vecs = sp_ctx.evecs[:, :c].float()
    top_vals = sp_ctx.evals[:c].float().clamp_min(1e-8)
    ctx_basis = top_vecs / top_vals.pow(0.25).unsqueeze(0)

    c_d = dct2_matrix(dim, dtype=torch.float32)
    packed_b, sc_b = quantize_pack_int4_columns(c_d @ ctx_basis)

    c_d_gpu = dct2_matrix(dim, device=device, dtype=torch.float32)
    proj_hat = c_d_gpu.T @ unpack_dequant_int4_columns(packed_b, sc_b, dim, device)
    mu_gpu = sp_ctx.mu.to(device=device, dtype=torch.float32)
    mu_np = np.ascontiguousarray(sp_ctx.mu.numpy().astype(np.float16))

    n_imgs, n_p, _ = build_tokens.shape
    total = n_imgs * n_p
    max_km = 120_000
    rng_cpu = torch.Generator().manual_seed(0)
    if total > max_km:
        flat_idx = torch.randperm(total, generator=rng_cpu)[:max_km]
        sampled = build_tokens[flat_idx // n_p, flat_idx % n_p]
        z_chunks = [
            (sampled[s0 : s0 + 8192].to(device=device, dtype=torch.float32) - mu_gpu) @ proj_hat
            for s0 in range(0, len(sampled), 8192)
        ]
        z_all = torch.cat(z_chunks, dim=0)
    else:
        z_chunks = [
            (build_tokens[s0 : s0 + 32].to(device=device, dtype=torch.float32).reshape(-1, dim) - mu_gpu) @ proj_hat
            for s0 in range(0, n_imgs, 32)
        ]
        z_all = torch.cat(z_chunks, dim=0)

    centers = farthest_point_coreset_kmeans(z_all, n_centers, device)
    pk_c, sc_c = quantize_pack_int4_rows(centers)
    return {
        "ctx_mu": mu_np,
        "ctx_basis": packed_b,
        "ctx_scales": sc_b,
        "ctx_centers": pk_c,
        "ctx_cscales": sc_c,
    }


@torch.no_grad()
def fit_shift_tolerant_pos_head(
    sp_coarse: PCASpectrum,
    build_coarse: torch.Tensor,
    cal_coarse: torch.Tensor,
    *,
    pos_dims: int = 16,
    grid_size: int = 14,
    window_radius: int = 1,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fit 14x14 shift-tolerant (3x3 min-match) positional prototype head (~9.2 KiB) + normal R^2_shift gate."""
    dim = sp_coarse.dim
    c = min(pos_dims, dim)
    top_vecs = sp_coarse.evecs[:, :c].float()
    c_d = dct2_matrix(dim, dtype=torch.float32)
    pk_p, sc_p = quantize_pack_int4_columns(c_d @ top_vecs)

    c_d_gpu = dct2_matrix(dim, device=device, dtype=torch.float32)
    proj_hat = c_d_gpu.T @ unpack_dequant_int4_columns(pk_p, sc_p, dim, device)  # (D, c)
    mu_gpu = sp_coarse.mu.to(device=device, dtype=torch.float32)

    def _grid_feats(toks: torch.Tensor) -> torch.Tensor:
        n_imgs, n_p, _ = toks.shape
        s_p = int(round(math.sqrt(n_p)))
        out = []
        for s0 in range(0, n_imgs, 32):
            xb = toks[s0 : s0 + 32].to(device=device, dtype=torch.float32)
            zb = ((xb - mu_gpu) @ proj_hat).transpose(1, 2).reshape(-1, c, s_p, s_p)
            zb = F.adaptive_avg_pool2d(zb, (grid_size, grid_size))
            out.append(zb)
        return torch.cat(out, dim=0)  # (N, c, G, G)

    b_grid = _grid_feats(build_coarse)  # (N_b, c, 14, 14)
    proto = b_grid.mean(dim=0)  # (c, 14, 14)

    # Quantize proto (c, 14, 14) to INT8
    proto_flat = proto.reshape(c, -1)
    psc = (proto_flat.abs().amax(dim=1) / 127.0).clamp_min(1e-7)
    pq = (proto_flat / psc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    proto_hat = (pq.float() * psc.unsqueeze(1)).reshape(c, grid_size, grid_size)

    # Compute shift-tolerant 3x3 min-distance on held-out calibration normal split
    c_grid = _grid_feats(cal_coarse)  # (N_c, c, 14, 14)
    d_cal = _score_pos_grid(c_grid, proto_hat, radius=window_radius)  # (N_c, 14, 14)

    # Compute Shift-Tolerant Spatial Predictability R^2_shift on calibration split
    global_var = (c_grid - c_grid.mean(dim=(0, 2, 3), keepdim=True)).square().sum(dim=1).mean().clamp_min(1e-6)
    pos_mse = d_cal.square().mean()
    r2_shift = float((1.0 - pos_mse / global_var).clamp(0.0, 1.0).item())
    # Smooth gate: active mainly when spatial layout is genuinely predictable (r2_shift > 0.55)
    gate = max(0.0, min(1.0, (r2_shift - 0.50) / 0.30))

    q50, q90 = torch.quantile(d_cal.flatten(), d_cal.new_tensor([0.50, 0.90]))
    stats = np.array([float(q50), float((q90 - q50).clamp_min(1e-4)), float(r2_shift), float(gate)], dtype=np.float32)

    return {
        "pos_pk": pk_p,
        "pos_sc": sc_p,
        "pos_proto": np.ascontiguousarray(pq.reshape(c, grid_size, grid_size).cpu().numpy()),
        "pos_psc": np.ascontiguousarray(psc.cpu().numpy().astype(np.float16)),
        "pos_stats": stats,
    }


def _score_pos_grid(z_grid: torch.Tensor, proto: torch.Tensor, *, radius: int = 1) -> torch.Tensor:
    """z_grid: (N, C, G, G), proto: (C, G, G) -> min L2 distance over (2r+1)x(2r+1) local spatial window."""
    n, c, g, _ = z_grid.shape
    p_pad = F.pad(proto.unsqueeze(0), (radius, radius, radius, radius), mode="replicate")  # (1, C, G+2r, G+2r)
    best_d2 = None
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            shifted = p_pad[:, :, dy : dy + g, dx : dx + g]  # (1, C, G, G)
            d2 = (z_grid - shifted).square().sum(dim=1)  # (N, G, G)
            best_d2 = d2 if best_d2 is None else torch.minimum(best_d2, d2)
    assert best_d2 is not None
    return best_d2.clamp_min(1e-12).sqrt()


def fit_pooled_qcal(rows: torch.Tensor) -> np.ndarray:
    """Pure pooled (q50, q90-q50) across all calibration pixels — zero spatial noise, 8 bytes/scale!"""
    # rows: (N, C, H, W)
    pooled = torch.quantile(rows.transpose(0, 1).flatten(1), rows.new_tensor([0.50, 0.90]), dim=1)  # (2, C)
    out = torch.stack([pooled[0], (pooled[1] - pooled[0]).clamp_min(1e-4)], dim=0)  # (2, C)
    return np.ascontiguousarray(out.cpu().numpy().astype(np.float16))


def load_v9_bank(
    payload: bytes,
    device: torch.device,
    *,
    true_bases: list[torch.Tensor] | None = None,
    compute_diagnostics: bool = True,
) -> dict:
    ld = load_class_bank(payload, device, true_bases=true_bases, compute_diagnostics=compute_diagnostics)
    extra = ld["extra_arrays"]
    c_d_cache: dict[int, torch.Tensor] = {}

    for idx, head in enumerate(ld["heads"]):
        dim = head["dim"]
        cw_key = f"col_w_{idx}"
        if cw_key in extra and head["m"] > 0:
            cw = torch.as_tensor(extra[cw_key], device=device, dtype=torch.float32)
            head["Q"] = F.normalize(head["Q"], dim=0) * cw.unsqueeze(0)

        if f"ctx_basis_{idx}" in extra:
            if dim not in c_d_cache:
                c_d_cache[dim] = dct2_matrix(dim, device=device, dtype=torch.float32)
            v_hat = unpack_dequant_int4_columns(extra[f"ctx_basis_{idx}"], extra[f"ctx_scales_{idx}"], dim, device)
            head["ctx_mu"] = torch.as_tensor(extra[f"ctx_mu_{idx}"], device=device, dtype=torch.float32)
            head["ctx_proj"] = c_d_cache[dim].T @ v_hat
            centers = unpack_dequant_int4_rows(extra[f"ctx_centers_{idx}"], extra[f"ctx_cscales_{idx}"], device)
            head["ctx_centers"] = centers
            head["ctx_centers_sq"] = centers.square().sum(dim=1)
        else:
            head["ctx_proj"] = None

        if f"qcal_{idx}" in extra:
            head["qcal"] = torch.as_tensor(extra[f"qcal_{idx}"], device=device, dtype=torch.float32)
        else:
            head["qcal"] = None

    if "pos_stats" in extra:
        dim0 = ld["heads"][0]["dim"]
        if dim0 not in c_d_cache:
            c_d_cache[dim0] = dct2_matrix(dim0, device=device, dtype=torch.float32)
        p_hat = c_d_cache[dim0].T @ unpack_dequant_int4_columns(extra["pos_pk"], extra["pos_sc"], dim0, device)
        pq = torch.as_tensor(extra["pos_proto"], device=device, dtype=torch.float32)
        psc = torch.as_tensor(extra["pos_psc"], device=device, dtype=torch.float32)
        ld["pos_head"] = {
            "mu": ld["heads"][0]["mu"],
            "proj": p_hat,
            "proto": pq * psc[:, None, None],
            "stats": extra["pos_stats"].astype(np.float32),
        }
    else:
        ld["pos_head"] = None

    if "gh_stats" in extra:
        dim_g = int(extra["gh_mu_d"].shape[0])
        ld["global_head"] = {
            "mu_d": torch.as_tensor(extra["gh_mu_d"], device=device, dtype=torch.float32),
            "proj_d": unpack_dequant_int4_columns(extra["gh_pk_d"], extra["gh_sc_d"], dim_g, device),
            "mu_e": torch.as_tensor(extra["gh_mu_e"], device=device, dtype=torch.float32),
            "proj_e": unpack_dequant_int4_columns(extra["gh_pk_e"], extra["gh_sc_e"], dim_g, device),
            "stats": extra["gh_stats"].astype(np.float32),
        }
    else:
        ld["global_head"] = None
    return ld


@torch.no_grad()
def _compute_scale_components_v9(
    tok_res: torch.Tensor,
    tok_ctx: torch.Tensor,
    head: dict,
    device: torch.device,
    *,
    res_mode: str = "sqrt",
    knn_k: int = 1,
    batch_size: int = 32,
) -> torch.Tensor:
    n_imgs, n_p, dim = tok_res.shape
    s_p = int(round(math.sqrt(n_p)))
    mu, q_mat, m = head["mu"], head["Q"], head["m"]
    has_ctx = head["ctx_proj"] is not None

    res_chunks, ctx_chunks = [], []
    for start in range(0, n_imgs, batch_size):
        x = tok_res[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        z = x - mu
        if m == 0:
            err = torch.zeros(z.shape[0], device=device, dtype=torch.float32)
        else:
            sq = (z @ q_mat).square()
            err = sq.mean(dim=-1).clamp_min(1e-12).sqrt() if res_mode == "sqrt" else sq.sum(dim=-1)
        res_chunks.append(err.reshape(-1, s_p, s_p))

        if has_ctx:
            xc = tok_ctx[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            zc = (xc - head["ctx_mu"]) @ head["ctx_proj"]
            centers = head["ctx_centers"]
            csq = head["ctx_centers_sq"]
            d2 = (zc.square().sum(dim=1, keepdim=True) + csq.unsqueeze(0) - 2.0 * (zc @ centers.T)).clamp_min(0.0)
            if knn_k <= 1:
                nearest = d2.amin(dim=1).sqrt()
            else:
                k_eff = min(knn_k, centers.shape[0])
                nearest = d2.topk(k_eff, dim=1, largest=False).values.sqrt().mean(dim=1)
            ctx_chunks.append(nearest.reshape(-1, s_p, s_p))

    res_map = torch.cat(res_chunks, dim=0)
    if has_ctx:
        return torch.stack([res_map, torch.cat(ctx_chunks, dim=0)], dim=1)
    return res_map.unsqueeze(1)


@torch.no_grad()
def score_v9_bank(
    res_tokens_per_scale: list[torch.Tensor],
    ctx_tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    deep_desc: torch.Tensor | None = None,
    early_desc: torch.Tensor | None = None,
    res_mode: str = "sqrt",
    ctx_weight: float = 0.18,
    knn_k: int = 1,
    pos_weight: float = 0.25,
    pos_tau: float = 2.5,
    blur_weight: float = 0.0,
    blur_k: int = 3,
    blur_sigma: float = 2.0,
    score_mode: str = "ghead",
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    sw = loaded_bank["header"]["sw"]
    mults = loaded_bank["extra_arrays"].get("scale_mult")

    scale_maps = []
    for idx, (tr, tc, head) in enumerate(zip(res_tokens_per_scale, ctx_tokens_per_scale, heads, strict=True)):
        raw = _compute_scale_components_v9(tr, tc, head, device, res_mode=res_mode, knn_k=knn_k, batch_size=batch_size)
        if head["qcal"] is not None:
            qc = head["qcal"]  # (2, C)
            center = qc[0].view(1, -1, 1, 1)
            spread = qc[1].view(1, -1, 1, 1)
            std_parts = (raw - center) / spread
            combined = (
                (1.0 - ctx_weight) * std_parts[:, 0] + ctx_weight * std_parts[:, 1]
                if std_parts.shape[1] == 2
                else std_parts[:, 0]
            )
            up = F.interpolate(combined.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        else:
            raw_m = raw[:, 0]
            if mults is not None:
                raw_m = raw_m * float(mults[idx])
            up = F.interpolate(raw_m.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            up = gaussian_blur_separable(up, k_size=3, sigma=4.0)
        scale_maps.append(up)

    heatmap = sum(float(w) * m for w, m in zip(sw, scale_maps, strict=True))

    # Optional Shift-Tolerant 14x14 Positional Prototype Hinged Excess
    ph = loaded_bank["pos_head"]
    if ph is not None and pos_weight > 0.0:
        q50, iqr, _, gate = (float(v) for v in ph["stats"])
        if gate > 1e-4:
            tok0 = res_tokens_per_scale[0]
            n_imgs, n_p, dim = tok0.shape
            s_p = int(round(math.sqrt(n_p)))
            g = ph["proto"].shape[-1]
            c_p = ph["proto"].shape[0]
            p_chunks = []
            for s0 in range(0, n_imgs, batch_size):
                xb = tok0[s0 : s0 + batch_size].to(device=device, dtype=torch.float32)
                zb = ((xb - ph["mu"]) @ ph["proj"]).transpose(1, 2).reshape(-1, c_p, s_p, s_p)
                zb = F.adaptive_avg_pool2d(zb, (g, g))
                p_chunks.append(_score_pos_grid(zb, ph["proto"], radius=1))
            d_pos = torch.cat(p_chunks, dim=0)
            z_pos = (d_pos - q50) / max(iqr, 1e-4)
            excess = F.relu(z_pos - pos_tau)
            up_pos = F.interpolate(excess.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            heatmap = heatmap + (pos_weight * gate) * up_pos

    if blur_weight > 0.0:
        heatmap = (1.0 - blur_weight) * heatmap + blur_weight * gaussian_blur_separable(
            heatmap, k_size=blur_k, sigma=blur_sigma
        )

    if score_mode == "mtop1p":
        score = mtop1p_score(heatmap, frac=0.01)
    elif score_mode == "mquant":
        score = multi_quantile_map_score(heatmap)
    elif score_mode == "ghead":
        gh = loaded_bank["global_head"]
        assert gh is not None and deep_desc is not None and early_desc is not None
        m50, miqr, d50, diqr, e50, eiqr, wd, we, hinge = (float(v) for v in gh["stats"])
        dd = deep_desc.to(device=device, dtype=torch.float32) - gh["mu_d"]
        pd = dd @ gh["proj_d"]
        rd = (dd.square().sum(dim=1) - pd.square().sum(dim=1)).clamp_min(0.0).sqrt()
        ee = early_desc.to(device=device, dtype=torch.float32) - gh["mu_e"]
        pe = ee @ gh["proj_e"]
        re = (ee.square().sum(dim=1) - pe.square().sum(dim=1)).clamp_min(0.0).sqrt()
        zm = (multi_quantile_map_score(heatmap) - m50) / miqr
        zd = (rd - d50) / diqr
        ze = (re - e50) / eiqr
        score = zm + wd * F.softplus(zd - hinge) + we * F.softplus(ze - hinge)
    else:
        raise ValueError(score_mode)

    return score, heatmap


@torch.no_grad()
def encode_v9_bank(
    res_spectra: list[PCASpectrum],
    ctx_spectra: list[PCASpectrum],
    build_res_toks: list[torch.Tensor],
    build_ctx_toks: list[torch.Tensor],
    cal_res_toks: list[torch.Tensor] | None,
    cal_ctx_toks: list[torch.Tensor] | None,
    *,
    build_deep: torch.Tensor | None = None,
    build_early: torch.Tensor | None = None,
    cal_deep: torch.Tensor | None = None,
    cal_early: torch.Tensor | None = None,
    scale_weights: tuple[float, ...],
    alloc_weights: tuple[float, ...],
    use_context: bool = True,
    ctx_dims: int = 32,
    n_centers: int = 512,
    use_qcal: bool = True,
    use_pos_head: bool = False,
    pos_weight: float = 0.25,
    pos_tau: float = 2.5,
    res_mode: str = "sqrt",
    ctx_weight: float = 0.18,
    knn_k: int = 1,
    blur_weight: float = 0.0,
    blur_k: int = 3,
    blur_sigma: float = 2.0,
    whiten_beta: float = 0.0,
    whiten_alpha: float = 0.5,
    use_ghead: bool = True,
    budget_bytes: int | None = 256 * 1024,
    device: torch.device,
) -> dict:
    n_scales = len(res_spectra)
    use_qr = whiten_beta <= 0.0
    n_ch = 2 if use_context else 1

    fixed_extras: dict[str, np.ndarray] = {}
    if use_context:
        for idx, (spc, btok) in enumerate(zip(ctx_spectra, build_ctx_toks, strict=True)):
            cc = fit_coreset_context_channel(spc, btok, ctx_dims=ctx_dims, n_centers=n_centers, device=device)
            for k, v in cc.items():
                fixed_extras[f"{k}_{idx}"] = v

    if use_pos_head:
        assert cal_res_toks is not None
        ph = fit_shift_tolerant_pos_head(res_spectra[0], build_res_toks[0], cal_res_toks[0], device=device)
        fixed_extras.update(ph)

    template_extras: dict[str, np.ndarray] = dict(fixed_extras)
    if not use_qcal:
        template_extras["scale_mult"] = np.ones((n_scales,), dtype=np.float32)
    if whiten_beta > 0.0:
        for idx, sp in enumerate(res_spectra):
            template_extras[f"col_w_{idx}"] = np.ones((sp.k_minor,), dtype=np.float16)
    if use_qcal:
        for idx in range(n_scales):
            template_extras[f"qcal_{idx}"] = np.ones((2, n_ch), dtype=np.float16)
    if use_ghead:
        assert build_deep is not None and build_early is not None
        dim_g = int(build_deep.shape[1])
        kd = min(12, max(1, len(build_deep) - 1), dim_g - 1)
        ke = min(8, max(1, len(build_early) - 1), dim_g - 1)
        template_extras["gh_mu_d"] = np.zeros((dim_g,), dtype=np.float16)
        template_extras["gh_pk_d"] = np.zeros((dim_g // 2, kd), dtype=np.uint8)
        template_extras["gh_sc_d"] = np.ones((kd,), dtype=np.float16)
        template_extras["gh_mu_e"] = np.zeros((dim_g,), dtype=np.float16)
        template_extras["gh_pk_e"] = np.zeros((dim_g // 2, ke), dtype=np.uint8)
        template_extras["gh_sc_e"] = np.ones((ke,), dtype=np.float16)
        template_extras["gh_stats"] = np.zeros((9,), dtype=np.float32)

    cfg = SubspaceCodecConfig(
        side_mode="minor", codec="int4_dct", use_qr=use_qr, budget_bytes=budget_bytes, scale_weights=scale_weights
    )
    caps, alloc_ok = allocate_columns_weighted(res_spectra, cfg, alloc_weights, extra_arrays=template_extras)
    scale_h = [build_left_dct_hessian(sp, gamma=0.01, device=device) for sp in res_spectra]

    def _pack(
        cur_caps: list[int],
        qcal_overrides: list[np.ndarray] | None = None,
        gh_override: dict[str, np.ndarray] | None = None,
    ) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
        extras: dict[str, np.ndarray] = dict(fixed_extras)

        if not use_qcal:
            smult = _compute_scale_mult(res_spectra, cur_caps, "matched_minor")
            assert smult is not None
            extras["scale_mult"] = smult

        for idx, (sp, cap) in enumerate(zip(res_spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(sp, "minor", max_cols=cap, minor_strategy="contiguous")
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            h_mat, c_d = scale_h[idx]
            v = (c_d.float() @ u_true.to(device)) if m > 0 else u_true.to(device)
            packed, sc = quantize_int4_gptq(v, h_mat, use_h_clip=False)
            arrays: dict[str, np.ndarray] = {"mu": mu_fp16, "basis": packed, "scales": sc}

            if whiten_beta > 0.0:
                extras[f"col_w_{idx}"] = _compute_whiten_weights(sp, m, whiten_beta, whiten_alpha)
            if use_qcal:
                extras[f"qcal_{idx}"] = (
                    qcal_overrides[idx] if qcal_overrides is not None else np.ones((2, n_ch), dtype=np.float16)
                )

            scale_metas.append({
                "dim": dim, "m": m, "full_m": full_m, "k_top": sp.k_top,
                "side": chosen_side, "codec": "int4_dct",
                "arrays": {
                    name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                    for name, arr in arrays.items()
                },
            })
            true_bases.append(u_true)
            for name in sorted(arrays.keys()):
                ordered.append(arrays[name])

        if use_ghead:
            if gh_override is not None:
                extras.update(gh_override)
            else:
                for k in ("gh_mu_d", "gh_pk_d", "gh_sc_d", "gh_mu_e", "gh_pk_e", "gh_sc_e", "gh_stats"):
                    extras[k] = template_extras[k]

        extra_meta = {}
        for name in sorted(extras.keys()):
            arr = np.ascontiguousarray(extras[name])
            extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            ordered.append(arr)

        header = {
            "v": 2,
            "side_mode": "minor",
            "codec": "int4_dct",
            "use_qr": use_qr,
            "minor_strategy": "contiguous",
            "alloc": "weighted",
            "sw": list(scale_weights),
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        return serialize_class_bank(header, ordered), header, true_bases

    cur_caps = list(caps)
    raw_bytes, header, true_bases = _pack(cur_caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    qcal_list: list[np.ndarray] | None = None
    if use_qcal:
        assert cal_res_toks is not None and cal_ctx_toks is not None
        ld0 = load_v9_bank(raw_bytes, device, compute_diagnostics=False)
        qcal_list = []
        for idx, (cr, cc, head) in enumerate(zip(cal_res_toks, cal_ctx_toks, ld0["heads"], strict=True)):
            raw_cal = _compute_scale_components_v9(cr, cc, head, device, res_mode=res_mode, knn_k=knn_k, batch_size=32)
            qcal_list.append(fit_pooled_qcal(raw_cal))
        del ld0
        raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list)

    if use_ghead:
        assert cal_res_toks is not None and cal_ctx_toks is not None
        assert build_deep is not None and build_early is not None and cal_deep is not None and cal_early is not None
        ld1 = load_v9_bank(raw_bytes, device, compute_diagnostics=False)
        _, cal_hm = score_v9_bank(
            cal_res_toks, cal_ctx_toks, ld1, device,
            res_mode=res_mode, ctx_weight=ctx_weight, knn_k=knn_k,
            pos_weight=pos_weight, pos_tau=pos_tau,
            blur_weight=blur_weight, blur_k=blur_k, blur_sigma=blur_sigma,
            score_mode="mquant",
        )
        gh_dict = fit_global_head_int4(build_deep, build_early, cal_deep, cal_early, cal_hm, device)
        del ld1, cal_hm
        raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list, gh_override=gh_dict)

    if budget_bytes is not None:
        feasible = bool(feasible and len(raw_bytes) <= budget_bytes)

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": len(zlib.compress(raw_bytes, level=6)),
        "feasible": bool(feasible),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
    }


def run_category_v9(
    dataset: str,
    category: str,
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    batch_size: int = 4,
) -> list[dict]:
    cat_key = f"{dataset}__{category}"
    ckpt_json = out_dir / "checkpoints" / f"{cat_key}.json"
    maps_npz = out_dir / "maps_cache" / f"{cat_key}.npz"
    if ckpt_json.exists() and maps_npz.exists():
        return json.loads(ckpt_json.read_text(encoding="utf-8"))

    raw_root = MVTEC_RAW if dataset == "mvtec_ad" else VISA_RAW
    manifest_path = locked_manifest(dataset, category)
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    cal_paths = split["splits"]["calibration"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    t0 = perf_counter()
    bf = extract_v9_features(build_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    cf = extract_v9_features(cal_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    tf = extract_v9_features(test_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_0 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_1 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_2m = fit_pca_spectrum(bf["v3_896_mid"], device=device)
    sp_2s = fit_pca_spectrum(bf["v3_896_sem"], device=device)

    res_specs = [sp_0, sp_1, sp_2m]
    ctx_specs_mid = [sp_0, sp_1, sp_2m]
    ctx_specs_sem = [sp_0, sp_1, sp_2s]

    b_res = [bf["v2_392"], bf["v2_784"], bf["v3_896_mid"]]
    c_res = [cf["v2_392"], cf["v2_784"], cf["v3_896_mid"]]
    t_res = [tf["v2_392"], tf["v2_784"], tf["v3_896_mid"]]

    b_sem = [bf["v2_392"], bf["v2_784"], bf["v3_896_sem"]]
    c_sem = [cf["v2_392"], cf["v2_784"], cf["v3_896_sem"]]
    t_sem = [tf["v2_392"], tf["v2_784"], tf["v3_896_sem"]]

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    # (tag, use_sem, use_ctx, use_qcal, use_pos, pos_w, pos_tau, res_mode, ctx_w, knn_k, blur_w, blur_k, wb, use_gh, sc_mode)
    arms = [
        ("V7_w45_ref_256k", False, False, False, False, 0.0, 2.5, "sq", 0.0, 1, 0.0, 3, 0.0, False, "mtop1p"),
        ("V9_pooled_qcal_256k", False, False, True, False, 0.0, 2.5, "sqrt", 0.0, 1, 0.0, 3, 0.0, True, "ghead"),
        ("V9_coreset512_qcal0_256k", False, True, True, False, 0.0, 2.5, "sqrt", 0.18, 1, 0.0, 3, 0.0, True, "ghead"),
        ("V9_coreset512_k3_256k", False, True, True, False, 0.0, 2.5, "sqrt", 0.18, 3, 0.0, 3, 0.0, True, "ghead"),
        ("V9_coreset512_sem_256k", True, True, True, False, 0.0, 2.5, "sqrt", 0.18, 1, 0.0, 3, 0.0, True, "ghead"),
        ("V9_coreset512_pos_256k", True, True, True, True, 0.25, 2.5, "sqrt", 0.18, 1, 0.0, 3, 0.0, True, "ghead"),
        ("V9_coreset512_pos_t15_256k", True, True, True, True, 0.35, 1.5, "sqrt", 0.18, 1, 0.0, 3, 0.0, True, "ghead"),
        ("V9_coreset512_pos_whiten_256k", True, True, True, True, 0.25, 2.5, "sqrt", 0.18, 1, 0.0, 3, 0.5, True, "ghead"),
        ("V9_coreset512_pos_blur9_256k", True, True, True, True, 0.25, 2.5, "sqrt", 0.18, 1, 0.35, 9, 0.5, True, "ghead"),
    ]

    for tag, use_sem, use_ctx, use_qcal, use_pos, pos_w, pos_tau, res_mode, ctx_w, knn_k, blur_w, blur_k, wb, use_gh, sc_mode in arms:
        c_specs = ctx_specs_sem if use_sem else ctx_specs_mid
        bc = b_sem if use_sem else b_res
        cc = c_sem if use_sem else c_res
        tc = t_sem if use_sem else t_res

        t_e = perf_counter()
        enc = encode_v9_bank(
            res_specs, c_specs, b_res, bc,
            c_res if (use_qcal or use_pos or use_gh) else None,
            cc if (use_qcal or use_pos or use_gh) else None,
            build_deep=bf["deep_desc"], build_early=bf["early_desc"],
            cal_deep=cf["deep_desc"], cal_early=cf["early_desc"],
            scale_weights=(0.20, 0.35, 0.45), alloc_weights=(0.20, 0.35, 0.45),
            use_context=use_ctx, ctx_dims=32, n_centers=512,
            use_qcal=use_qcal, use_pos_head=use_pos, pos_weight=pos_w, pos_tau=pos_tau,
            res_mode=res_mode, ctx_weight=ctx_w, knn_k=knn_k,
            blur_weight=blur_w, blur_k=blur_k, blur_sigma=2.0,
            whiten_beta=wb, whiten_alpha=0.5, use_ghead=use_gh,
            budget_bytes=256 * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v9_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v9_bank(
            t_res, tc, ld, device,
            deep_desc=tf["deep_desc"], early_desc=tf["early_desc"],
            res_mode=res_mode, ctx_weight=ctx_w, knn_k=knn_k,
            pos_weight=pos_w, pos_tau=pos_tau,
            blur_weight=blur_w, blur_k=blur_k, blur_sigma=2.0,
            score_mode=sc_mode, batch_size=32,
        )
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        diags = ld["diagnostics"]
        r2_s = float(ld["pos_head"]["stats"][2]) if ld["pos_head"] is not None else -1.0
        gate_s = float(ld["pos_head"]["stats"][3]) if ld["pos_head"] is not None else -1.0
        rows.append({
            "dataset": dataset,
            "category": category,
            "tag": tag,
            "budget_kib": 256,
            "feasible": int(enc["feasible"]),
            "raw_bytes": enc["raw_bytes"],
            "raw_kib": enc["raw_bytes"] / 1024.0,
            "cols": "/".join(str(c) for c in enc["cols_per_scale"]),
            "full_ranks": "/".join(str(c) for c in enc["full_ranks"]),
            "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
            "pos_r2": r2_s,
            "pos_gate": gate_s,
            "encode_ms": enc_ms,
            "load_ms": ld["load_ms"],
            "aupro_05_pct": 100.0 * met["aupro_05"],
            "aupro_30_pct": 100.0 * met["aupro_30"],
            "small_aupro_05_pct": (100.0 * met["small_aupro_05"]) if met["small_aupro_05"] is not None else None,
            "small_frac_aupro_05_pct": (100.0 * met["small_frac_aupro_05"]) if met["small_frac_aupro_05"] is not None else None,
            "pixel_ap_pct": 100.0 * met["pixel_ap"],
            "pixel_auroc_pct": 100.0 * met["pixel_auroc"],
            "image_auroc_pct": 100.0 * met["image_auroc"],
            "image_ap_pct": 100.0 * met["image_ap"],
        })
        cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del bf, cf, tf, evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{dataset}/{category}] done ({len(rows)} arms, feat={ext_sec:.1f}s)", flush=True)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(r["tag"], []).append(r)
    out = []
    for tag, items in by_tag.items():
        mv = [x for x in items if x["dataset"] == "mvtec_ad"]
        vi = [x for x in items if x["dataset"] == "visa"]

        def _mean(xs: list[dict], k: str) -> float | None:
            vals = [float(x[k]) for x in xs if x[k] is not None]
            return float(np.mean(vals)) if vals else None

        def _eq(k: str) -> float | None:
            m, v = _mean(mv, k), _mean(vi, k)
            return 0.5 * (m + v) if (m is not None and v is not None) else (m if m is not None else v)

        out.append({
            "tag": tag,
            "budget_kib": items[0]["budget_kib"],
            "n_cats": len(items),
            "feasible_ok": sum(x["feasible"] for x in items),
            "rank_def_cnt": sum(x["rank_deficient_any"] for x in items),
            "raw_kib_eq": _eq("raw_kib"),
            "raw_kib_max": max(float(x["raw_kib"]) for x in items),
            "mvtec_aupro05": _mean(mv, "aupro_05_pct"),
            "visa_aupro05": _mean(vi, "aupro_05_pct"),
            "dev_aupro05": _eq("aupro_05_pct"),
            "dev_small_pro05": _eq("small_aupro_05_pct"),
            "dev_pixel_ap": _eq("pixel_ap_pct"),
            "dev_image_auroc": _eq("image_auroc_pct"),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("pilot10", "dev27"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = ROOT / f"outputs_v9_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v9(ds, cat, enc_v2, enc_v3, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
