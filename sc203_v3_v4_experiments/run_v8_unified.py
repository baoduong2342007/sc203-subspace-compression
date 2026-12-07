"""V8 Unified Runner (Iteration 1): Orthogonal Dual-Channel (S_minor + S_top Context k-NN)
+ Spatial q50/q90 Calibration + Multi-Quantile / Background-Regressed / GlobalHeadV2 Image Scoring
strictly inside <= 256 KiB uncompressed SC3B.

Strictly normal-only fitting (`build` for PCA/GPTQ/K-Means/GlobalPCA; held-out `calibration` for q50/q90 & image cal).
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

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def extract_v8_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract L2-normalized (v2_392, v2_784, v3_896_b59) + FREE (deep_desc, early_desc) from 392px pass."""
    tf392 = build_transform(392, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v2_784, out_v3_896 = [], [], []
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

            deep_desc = torch.cat([F.normalize(deep_pref, dim=-1), F.normalize(deep_tok.mean(1), dim=-1)], dim=-1)
            early_desc = torch.cat(
                [F.normalize(early_tok.mean(1), dim=-1), F.normalize(early_tok.std(1), dim=-1)], dim=-1
            )
            out_deep.append(deep_desc.half().cpu())
            out_early.append(early_desc.half().cpu())
            out_v2_392.append(F.normalize(deep_tok, dim=-1).half().cpu())
            del b392, lv2_0, early_tok, deep_tok, deep_pref, deep_desc, early_desc

            b784 = torch.stack([x[1] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_1 = enc_v2.forward_intermediates(
                b784, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            f784 = sum(t.float() for t in lv2_1) / 5.0
            out_v2_784.append(F.normalize(f784, dim=-1).half().cpu())
            del b784, lv2_1, f784

            b896_full = torch.stack([x[2] for x in items], dim=0)
            sub_bs = min(2, len(items)) if b896_full.shape[0] > 2 else b896_full.shape[0]
            sub_chunks = []
            try:
                b896 = b896_full.to(device=device, dtype=torch.float16, non_blocking=True)
                lv3 = enc_v3.forward_intermediates(
                    b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                f896 = sum(t.float() for t in lv3) / 5.0
                sub_chunks.append(F.normalize(f896, dim=-1).half().cpu())
                del b896, lv3, f896
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for s0 in range(0, b896_full.shape[0], sub_bs):
                    b896 = b896_full[s0 : s0 + sub_bs].to(device=device, dtype=torch.float16, non_blocking=True)
                    lv3 = enc_v3.forward_intermediates(
                        b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                    )
                    f896 = sum(t.float() for t in lv3) / 5.0
                    sub_chunks.append(F.normalize(f896, dim=-1).half().cpu())
                    del b896, lv3, f896
            out_v3_896.append(torch.cat(sub_chunks, dim=0) if len(sub_chunks) > 1 else sub_chunks[0])

    return {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_896": torch.cat(out_v3_896, dim=0),
        "deep_desc": torch.cat(out_deep, dim=0),
        "early_desc": torch.cat(out_early, dim=0),
    }


def quantize_centers_int8(centers: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension symmetric INT8 quantization of (K, C) prototype centers."""
    sc = (centers.abs().amax(dim=0) / 127.0).clamp_min(1e-7)
    q = (centers / sc.unsqueeze(0)).round().clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(sc.cpu().numpy().astype(np.float16))


def dequantize_centers_int8(q_np: np.ndarray, sc_np: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(q_np, device=device, dtype=torch.float32) * torch.as_tensor(sc_np, device=device, dtype=torch.float32).unsqueeze(0)


@torch.no_grad()
def fit_context_channel(
    sp: PCASpectrum,
    build_tokens: torch.Tensor,
    *,
    ctx_dims: int = 48,
    n_centers: int = 256,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fit Left-DCT INT4 top-subspace context basis + INT8 K-Means prototype centers strictly on build tokens."""
    dim = sp.dim
    c = min(ctx_dims, dim)
    top_vecs = sp.evecs[:, :c].float()
    top_vals = sp.evals[:c].float().clamp_min(1e-8)
    ctx_basis = top_vecs / top_vals.pow(0.25).unsqueeze(0)

    c_d = dct2_matrix(dim, dtype=torch.float32)
    v = c_d @ ctx_basis
    packed_b, sc_b = quantize_pack_int4_columns(v)

    # Reconstruct exact quantized context projection on GPU before K-Means
    c_d_gpu = dct2_matrix(dim, device=device, dtype=torch.float32)
    v_hat = unpack_dequant_int4_columns(packed_b, sc_b, dim, device)
    proj_hat = c_d_gpu.T @ v_hat  # (D, C)
    mu_gpu = sp.mu.to(device=device, dtype=torch.float32)

    # Project build tokens in chunks to keep VRAM low
    n_imgs, n_p, _ = build_tokens.shape
    total = n_imgs * n_p
    # Subsample up to 120k patches deterministically if huge (e.g. VisA 500x3136 = 1.5M patches) for fast K-Means
    max_km = 120_000
    rng_cpu = torch.Generator().manual_seed(0)
    if total > max_km:
        flat_idx = torch.randperm(total, generator=rng_cpu)[:max_km]
        img_idx = flat_idx // n_p
        pat_idx = flat_idx % n_p
        sampled = build_tokens[img_idx, pat_idx]
        z_chunks = []
        for s0 in range(0, len(sampled), 8192):
            xb = sampled[s0 : s0 + 8192].to(device=device, dtype=torch.float32)
            z_chunks.append((xb - mu_gpu) @ proj_hat)
        z_all = torch.cat(z_chunks, dim=0)
    else:
        z_chunks = []
        for s0 in range(0, n_imgs, 32):
            xb = build_tokens[s0 : s0 + 32].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z_chunks.append((xb - mu_gpu) @ proj_hat)
        z_all = torch.cat(z_chunks, dim=0)

    k_eff = min(n_centers, len(z_all))
    rng_gpu = torch.Generator(device=device).manual_seed(0)
    centers = z_all[torch.randperm(len(z_all), generator=rng_gpu, device=device)[:k_eff]].clone()
    for _ in range(10):
        sums = torch.zeros_like(centers)
        counts = centers.new_zeros((k_eff, 1))
        for blk in z_all.split(4096):
            ids = torch.cdist(blk, centers).argmin(dim=1)
            oh = F.one_hot(ids, k_eff).to(z_all.dtype)
            sums += oh.T @ blk
            counts += oh.sum(dim=0, keepdim=False).unsqueeze(1)
        centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)

    q_c, sc_c = quantize_centers_int8(centers)
    return {
        "ctx_basis": packed_b,
        "ctx_scales": sc_b,
        "ctx_centers": q_c,
        "ctx_cscales": sc_c,
    }


def multi_quantile_map_score(heatmap: torch.Tensor) -> torch.Tensor:
    flat = heatmap.flatten(1)
    n_pix = flat.shape[1]
    k02 = max(1, round(n_pix * 0.002))
    k10 = max(1, round(n_pix * 0.010))
    k30 = max(1, round(n_pix * 0.030))
    return (
        0.55 * flat.topk(k02, dim=1).values.mean(dim=1)
        + 0.30 * flat.topk(k10, dim=1).values.mean(dim=1)
        + 0.15 * flat.topk(k30, dim=1).values.mean(dim=1)
    )


def fit_spatial_qcal(rows: torch.Tensor, alpha: float = 0.25) -> np.ndarray:
    """Fit spatially-blended (q50, q90-q50) calibration on held-out calibration normal maps (N, C, H, W)."""
    q = torch.quantile(rows, rows.new_tensor([0.50, 0.90]), dim=0)  # (2, C, H, W)
    pooled = torch.quantile(rows.transpose(0, 1).flatten(1), rows.new_tensor([0.50, 0.90]), dim=1)  # (2, C)
    loc = F.adaptive_avg_pool2d(q, (14, 14))  # (2, C, 14, 14)
    levels = alpha * loc + (1.0 - alpha) * pooled[:, :, None, None]
    out = torch.stack([levels[0], (levels[1] - levels[0]).clamp_min(1e-4)], dim=0)  # (2, C, 14, 14)
    return np.ascontiguousarray(out.cpu().numpy().astype(np.float16))


def tail_signature(parts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """parts: (N, C, H, W) standardized maps -> (peaks (N, C), background (N, C))."""
    flat = parts.flatten(2)
    w = flat.shape[2]
    fine = flat.topk(max(1, round(w * 0.002)), dim=2).values.mean(dim=2)
    broad = flat.topk(max(1, round(w * 0.010)), dim=2).values.mean(dim=2)
    return 0.5 * (fine + broad), torch.quantile(flat, 0.80, dim=2)


def fit_image_cal(sig: torch.Tensor) -> np.ndarray:
    """Background-regressed robust image calibration: sig shape (N, 2, B)."""
    peaks, bg = sig.unbind(dim=1)
    bg_mean = bg.mean(dim=0)
    b = bg - bg_mean
    slope = ((b * (peaks - peaks.mean(dim=0))).mean(dim=0) / b.square().mean(dim=0).clamp_min(1e-5)).clamp(0.0, 2.0)
    slope = slope * 0.5
    adj = peaks - slope * b
    center, upper = torch.quantile(adj, adj.new_tensor([0.50, 0.90]), dim=0)
    out = torch.stack((bg_mean, slope, center, (upper - center).clamp_min(0.01)), dim=0)
    return np.ascontiguousarray(out.cpu().numpy().astype(np.float32))


@torch.no_grad()
def fit_global_head_int4(
    build_deep: torch.Tensor,
    build_early: torch.Tensor,
    cal_deep: torch.Tensor,
    cal_early: torch.Tensor,
    cal_hm: torch.Tensor,
    device: torch.device,
    *,
    k_deep: int = 12,
    k_early: int = 8,
    w_deep: float = 0.20,
    w_early: float = 0.16,
    hinge: float = 0.50,
) -> dict[str, np.ndarray]:
    """Fit compact INT4-quantized GlobalHeadV2 (deep 5..9 + early 1,3 PCA residuals) strictly on normal splits."""

    def _fit_one(x_b: torch.Tensor, k_keep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        xb = x_b.to(device=device, dtype=torch.float32)
        mu = xb.mean(dim=0)
        xc = xb - mu
        _, sv, vt = torch.linalg.svd(xc, full_matrices=False)
        k = min(k_keep, max(1, len(sv) - 1), xb.shape[1] - 1)
        basis = vt[:k].T.contiguous()  # (D, k)
        packed, sc = quantize_pack_int4_columns(basis.cpu())
        proj_hat = unpack_dequant_int4_columns(packed, sc, xb.shape[1], device)
        return (
            np.ascontiguousarray(mu.cpu().numpy().astype(np.float16)),
            packed,
            sc,
            mu,
            proj_hat,
        )

    mu_d_np, pk_d, sc_d, mu_d_g, proj_d_g = _fit_one(build_deep, k_deep)
    mu_e_np, pk_e, sc_e, mu_e_g, proj_e_g = _fit_one(build_early, k_early)

    def _res(x: torch.Tensor, mu_g: torch.Tensor, proj_g: torch.Tensor) -> torch.Tensor:
        d = x.to(device=device, dtype=torch.float32) - mu_g
        p = d @ proj_g
        return (d.square().sum(dim=1) - p.square().sum(dim=1)).clamp_min(0.0).sqrt()

    cd = _res(cal_deep, mu_d_g, proj_d_g)
    ce = _res(cal_early, mu_e_g, proj_e_g)
    cm = multi_quantile_map_score(cal_hm)
    m50, m90 = torch.quantile(cm, cm.new_tensor([0.50, 0.90]))
    d50, d90 = torch.quantile(cd, cd.new_tensor([0.50, 0.90]))
    e50, e90 = torch.quantile(ce, ce.new_tensor([0.50, 0.90]))
    stats = np.array(
        [
            float(m50), float((m90 - m50).clamp_min(1e-3)),
            float(d50), float((d90 - d50).clamp_min(1e-4)),
            float(e50), float((e90 - e50).clamp_min(1e-4)),
            float(w_deep), float(w_early), float(hinge),
        ],
        dtype=np.float32,
    )
    return {
        "gh_mu_d": mu_d_np, "gh_pk_d": pk_d, "gh_sc_d": sc_d,
        "gh_mu_e": mu_e_np, "gh_pk_e": pk_e, "gh_sc_e": sc_e,
        "gh_stats": stats,
    }


def load_v8_bank(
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
            head["ctx_proj"] = c_d_cache[dim].T @ v_hat
            centers = dequantize_centers_int8(extra[f"ctx_centers_{idx}"], extra[f"ctx_cscales_{idx}"], device)
            head["ctx_centers"] = centers
            head["ctx_centers_sq"] = centers.square().sum(dim=1)
        else:
            head["ctx_proj"] = None

        if f"qcal_{idx}" in extra:
            head["qcal"] = torch.as_tensor(extra[f"qcal_{idx}"], device=device, dtype=torch.float32)
        else:
            head["qcal"] = None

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

    ld["img_cal"] = torch.as_tensor(extra["img_cal"], device=device, dtype=torch.float32) if "img_cal" in extra else None
    return ld


@torch.no_grad()
def _compute_scale_components(
    tok: torch.Tensor,
    head: dict,
    device: torch.device,
    *,
    res_mode: str = "sqrt",
    batch_size: int = 32,
) -> torch.Tensor:
    """Return raw per-scale maps (N, C, S, S) where C=1 (res) or C=2 (res, ctx_knn)."""
    n_imgs, n_p, dim = tok.shape
    s_p = int(round(math.sqrt(n_p)))
    mu, q_mat, m = head["mu"], head["Q"], head["m"]
    ctx_proj = head["ctx_proj"]
    has_ctx = ctx_proj is not None

    res_chunks, ctx_chunks = [], []
    for start in range(0, n_imgs, batch_size):
        x = tok[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        z = x - mu
        if m == 0:
            err = torch.zeros(z.shape[0], device=device, dtype=torch.float32)
        else:
            sq = (z @ q_mat).square()
            if res_mode == "sqrt":
                err = sq.mean(dim=-1).clamp_min(1e-12).sqrt()
            elif res_mode == "sq":
                err = sq.sum(dim=-1)
            else:
                raise ValueError(res_mode)
        res_chunks.append(err.reshape(-1, s_p, s_p))

        if has_ctx:
            zc = z @ ctx_proj  # (B*P, C)
            centers = head["ctx_centers"]
            csq = head["ctx_centers_sq"]
            d2 = (zc.square().sum(dim=1, keepdim=True) + csq.unsqueeze(0) - 2.0 * (zc @ centers.T)).clamp_min(0.0)
            nearest = d2.amin(dim=1).sqrt()
            ctx_chunks.append(nearest.reshape(-1, s_p, s_p))

    res_map = torch.cat(res_chunks, dim=0)
    if has_ctx:
        ctx_map = torch.cat(ctx_chunks, dim=0)
        return torch.stack([res_map, ctx_map], dim=1)  # (N, 2, S, S)
    return res_map.unsqueeze(1)  # (N, 1, S, S)


@torch.no_grad()
def score_v8_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    deep_desc: torch.Tensor | None = None,
    early_desc: torch.Tensor | None = None,
    res_mode: str = "sqrt",
    ctx_weight: float = 0.18,
    blur_weight: float = 0.0,
    score_mode: str = "mquant",
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    return_signature: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    sw = loaded_bank["header"]["sw"]
    mults = loaded_bank["extra_arrays"].get("scale_mult")

    scale_maps = []
    signatures = []

    for idx, (tok, head) in enumerate(zip(tokens_per_scale, heads, strict=True)):
        raw = _compute_scale_components(tok, head, device, res_mode=res_mode, batch_size=batch_size)
        if head["qcal"] is not None:
            center, spread = F.interpolate(head["qcal"], raw.shape[-2:], mode="bilinear", align_corners=False)
            std_parts = (raw - center.unsqueeze(0)) / spread.unsqueeze(0)
            if std_parts.shape[1] == 2:
                combined = (1.0 - ctx_weight) * std_parts[:, 0] + ctx_weight * std_parts[:, 1]
            else:
                combined = std_parts[:, 0]
            if return_signature or loaded_bank["img_cal"] is not None:
                signatures.append(tail_signature(std_parts))
            up = F.interpolate(combined.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        else:
            raw_m = raw[:, 0]
            if mults is not None:
                raw_m = raw_m * float(mults[idx])
            up = F.interpolate(raw_m.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            up = gaussian_blur_separable(up, k_size=3, sigma=4.0)
        scale_maps.append(up)

    heatmap = sum(float(w) * m for w, m in zip(sw, scale_maps, strict=True))

    if blur_weight > 0.0 and not return_signature:
        heatmap = (1.0 - blur_weight) * heatmap + blur_weight * gaussian_blur_separable(heatmap, k_size=3, sigma=2.0)

    if return_signature:
        topk_n = max(1, round(100 * (out_size[0] * out_size[1]) / (224 * 224)))
        base_sc = heatmap.flatten(1).topk(topk_n, dim=1).values.mean(dim=1)
        bg = torch.quantile(heatmap.flatten(1), 0.80, dim=1)
        signatures.append((base_sc.unsqueeze(1), bg.unsqueeze(1)))
        peaks, bgs = [torch.cat(items, dim=1) for items in zip(*signatures, strict=True)]
        return base_sc, heatmap, torch.stack((peaks, bgs), dim=1)

    if score_mode == "mtop1p":
        score = mtop1p_score(heatmap, frac=0.01)
    elif score_mode == "mquant":
        score = multi_quantile_map_score(heatmap)
    elif score_mode == "imgcal":
        assert loaded_bank["img_cal"] is not None
        topk_n = max(1, round(100 * (out_size[0] * out_size[1]) / (224 * 224)))
        base_sc = heatmap.flatten(1).topk(topk_n, dim=1).values.mean(dim=1)
        bg = torch.quantile(heatmap.flatten(1), 0.80, dim=1)
        signatures.append((base_sc.unsqueeze(1), bg.unsqueeze(1)))
        peaks, bgs = [torch.cat(items, dim=1) for items in zip(*signatures, strict=True)]
        normal_bg, slope, center, scale = loaded_bank["img_cal"]
        z = (peaks - slope * (bgs - normal_bg) - center) / scale
        branches = z[:, :-1]
        k2 = min(2, branches.shape[1])
        score = 0.40 * z[:, -1] + 0.35 * branches.mean(dim=1) + 0.25 * branches.topk(k2, dim=1).values.mean(dim=1)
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
        raise ValueError(f"Unknown score_mode: {score_mode}")

    return score, heatmap


@torch.no_grad()
def encode_v8_bank(
    spectra: list[PCASpectrum],
    build_tokens_per_scale: list[torch.Tensor],
    cal_tokens_per_scale: list[torch.Tensor] | None,
    *,
    build_deep: torch.Tensor | None = None,
    build_early: torch.Tensor | None = None,
    cal_deep: torch.Tensor | None = None,
    cal_early: torch.Tensor | None = None,
    scale_weights: tuple[float, ...],
    alloc_weights: tuple[float, ...],
    use_context: bool = True,
    ctx_dims: int = 48,
    n_centers: int = 256,
    use_qcal: bool = True,
    cal_alpha: float = 0.25,
    res_mode: str = "sqrt",
    ctx_weight: float = 0.18,
    blur_weight: float = 0.0,
    whiten_beta: float = 0.0,
    whiten_alpha: float = 0.5,
    img_head: str = "none",
    budget_bytes: int | None = 256 * 1024,
    device: torch.device,
) -> dict:
    """Encode unified V8 bank strictly inside budget_bytes with exact uncompressed SC3B accounting."""
    n_scales = len(spectra)
    use_qr = whiten_beta <= 0.0
    n_ch = 2 if use_context else 1

    # Pre-fit context channels (independent of U_minor caps!)
    fixed_extras: dict[str, np.ndarray] = {}
    if use_context:
        for idx, (sp, btok) in enumerate(zip(spectra, build_tokens_per_scale, strict=True)):
            cc = fit_context_channel(sp, btok, ctx_dims=ctx_dims, n_centers=n_centers, device=device)
            for k, v in cc.items():
                fixed_extras[f"{k}_{idx}"] = v

    # Template extras for exact byte reservation before allocating U_minor caps
    template_extras: dict[str, np.ndarray] = dict(fixed_extras)
    if not use_qcal:
        template_extras["scale_mult"] = np.ones((n_scales,), dtype=np.float32)
    if whiten_beta > 0.0:
        for idx, sp in enumerate(spectra):
            template_extras[f"col_w_{idx}"] = np.ones((sp.k_minor,), dtype=np.float16)
    if use_qcal:
        for idx in range(n_scales):
            template_extras[f"qcal_{idx}"] = np.ones((2, n_ch, 14, 14), dtype=np.float16)
    if img_head == "imgcal":
        n_branches = n_scales * n_ch + 1
        template_extras["img_cal"] = np.ones((4, n_branches), dtype=np.float32)
    elif img_head == "ghead":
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
    caps, alloc_ok = allocate_columns_weighted(spectra, cfg, alloc_weights, extra_arrays=template_extras)
    scale_h = [build_left_dct_hessian(sp, gamma=0.01, device=device) for sp in spectra]

    def _pack(
        cur_caps: list[int],
        qcal_overrides: list[np.ndarray] | None = None,
        img_cal_override: np.ndarray | None = None,
        gh_override: dict[str, np.ndarray] | None = None,
    ) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
        extras: dict[str, np.ndarray] = dict(fixed_extras)

        if not use_qcal:
            smult = _compute_scale_mult(spectra, cur_caps, "matched_minor")
            assert smult is not None
            extras["scale_mult"] = smult

        for idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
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
                    qcal_overrides[idx]
                    if qcal_overrides is not None
                    else np.ones((2, n_ch, 14, 14), dtype=np.float16)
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

        if img_head == "imgcal":
            extras["img_cal"] = (
                img_cal_override
                if img_cal_override is not None
                else template_extras["img_cal"]
            )
        elif img_head == "ghead":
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

    # Fit held-out spatial q50/q90 calibration on calibration split
    qcal_list: list[np.ndarray] | None = None
    if use_qcal:
        assert cal_tokens_per_scale is not None
        ld0 = load_v8_bank(raw_bytes, device, compute_diagnostics=False)
        qcal_list = []
        for idx, (ctok, head) in enumerate(zip(cal_tokens_per_scale, ld0["heads"], strict=True)):
            raw_cal = _compute_scale_components(ctok, head, device, res_mode=res_mode, batch_size=32)
            qcal_list.append(fit_spatial_qcal(raw_cal, alpha=cal_alpha))
        del ld0
        raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list)

    # Fit held-out image calibration or GlobalHeadV2 on calibration split
    if img_head == "imgcal":
        assert cal_tokens_per_scale is not None
        ld1 = load_v8_bank(raw_bytes, device, compute_diagnostics=False)
        _, _, cal_sig = score_v8_bank(
            cal_tokens_per_scale, ld1, device, res_mode=res_mode, ctx_weight=ctx_weight,
            blur_weight=0.0, return_signature=True,
        )
        img_cal_arr = fit_image_cal(cal_sig)
        del ld1, cal_sig
        raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list, img_cal_override=img_cal_arr)
    elif img_head == "ghead":
        assert cal_tokens_per_scale is not None and build_deep is not None and build_early is not None
        assert cal_deep is not None and cal_early is not None
        ld1 = load_v8_bank(raw_bytes, device, compute_diagnostics=False)
        _, cal_hm = score_v8_bank(
            cal_tokens_per_scale, ld1, device, res_mode=res_mode, ctx_weight=ctx_weight,
            blur_weight=blur_weight, score_mode="mquant",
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


def run_category_v8(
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
    bf = extract_v8_features(build_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    cf = extract_v8_features(cal_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    tf = extract_v8_features(test_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_0 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_1 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_2 = fit_pca_spectrum(bf["v3_896"], device=device)
    specs = [sp_0, sp_1, sp_2]
    b_toks = [bf["v2_392"], bf["v2_784"], bf["v3_896"]]
    c_toks = [cf["v2_392"], cf["v2_784"], cf["v3_896"]]
    t_toks = [tf["v2_392"], tf["v2_784"], tf["v3_896"]]

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    # (tag, sw, aw, use_ctx, use_qcal, cal_alpha, res_mode, ctx_w, blur_w, whiten_beta, img_head, score_mode, budget_kib)
    arms = [
        ("V7_w45_ref_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), False, False, 0.0, "sq", 0.0, 0.0, 0.0, "none", "mtop1p", 256),
        ("V8_sqrt_qcal_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), False, True, 0.25, "sqrt", 0.0, 0.0, 0.0, "none", "mquant", 256),
        ("V8_dualch_qcal_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.25, "sqrt", 0.18, 0.0, 0.0, "none", "mquant", 256),
        ("V8_dualch_qcal_ctx30_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.25, "sqrt", 0.30, 0.0, 0.0, "none", "mquant", 256),
        ("V8_dualch_whiten_qcal_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.25, "sqrt", 0.18, 0.0, 0.5, "none", "mquant", 256),
        ("V8_dualch_qcal_imgcal_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.25, "sqrt", 0.18, 0.0, 0.0, "imgcal", "imgcal", 256),
        ("V8_dualch_qcal_ghead_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.25, "sqrt", 0.18, 0.0, 0.0, "ghead", "ghead", 256),
        ("V8_dualch_full_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.25, "sqrt", 0.18, 0.25, 0.5, "ghead", "ghead", 256),
        ("V8_dualch_full_a05_256k", (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, True, 0.50, "sqrt", 0.18, 0.25, 0.5, "ghead", "ghead", 256),
    ]

    for tag, sw, aw, use_ctx, use_qcal, cal_a, res_mode, ctx_w, blur_w, wb, img_h, sc_mode, b_kib in arms:
        t_e = perf_counter()
        enc = encode_v8_bank(
            specs,
            b_toks,
            c_toks if (use_qcal or img_h != "none") else None,
            build_deep=bf["deep_desc"],
            build_early=bf["early_desc"],
            cal_deep=cf["deep_desc"],
            cal_early=cf["early_desc"],
            scale_weights=sw,
            alloc_weights=aw,
            use_context=use_ctx,
            ctx_dims=48,
            n_centers=256,
            use_qcal=use_qcal,
            cal_alpha=cal_a,
            res_mode=res_mode,
            ctx_weight=ctx_w,
            blur_weight=blur_w,
            whiten_beta=wb,
            whiten_alpha=0.5,
            img_head=img_h,
            budget_bytes=b_kib * 1024,
            device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v8_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v8_bank(
            t_toks,
            ld,
            device,
            deep_desc=tf["deep_desc"],
            early_desc=tf["early_desc"],
            res_mode=res_mode,
            ctx_weight=ctx_w,
            blur_weight=blur_w,
            score_mode=sc_mode,
            batch_size=32,
        )
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        diags = ld["diagnostics"]
        rows.append({
            "dataset": dataset,
            "category": category,
            "tag": tag,
            "budget_kib": b_kib,
            "feasible": int(enc["feasible"]),
            "raw_bytes": enc["raw_bytes"],
            "raw_kib": enc["raw_bytes"] / 1024.0,
            "cols": "/".join(str(c) for c in enc["cols_per_scale"]),
            "full_ranks": "/".join(str(c) for c in enc["full_ranks"]),
            "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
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

    out_dir = ROOT / f"outputs_v8_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v8(ds, cat, enc_v2, enc_v3, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
