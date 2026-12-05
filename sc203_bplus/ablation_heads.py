"""System-level ablation heads (2x2 spatial cal x K-Means context, blur, GlobalHead) and exact v1/v2 runners.

Supports both:
  1. Pure additive component ablation (fixed residual rank, reporting exact added raw bytes)
  2. Budget-constrained system comparison (subtracting head raw bytes BEFORE allocating basis columns)
"""

from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

from .subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    encode_class_bank,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    quantize_int8_columns,
    score_single_scale_tokens,
)


def fit_kmeans_context(
    tokens: torch.Tensor,
    spectrum: PCASpectrum,
    device: torch.device,
    *,
    context_dims: int = 48,
    n_centers: int = 320,
    max_patches: int = 49152,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Fit whitened top-c K-Means context head (INT8 projection + FP16 centers), RAM-safe for memmaps."""
    n_imgs, n_patches, dim = int(tokens.shape[0]), int(tokens.shape[1]), int(tokens.shape[2])
    total = n_imgs * n_patches
    if total > max_patches:
        rng = np.random.default_rng(seed)
        per_img = max(1, max_patches // max(n_imgs, 1))
        chunks = []
        for i in range(n_imgs):
            k_take = min(n_patches, per_img)
            pids = rng.choice(n_patches, k_take, replace=False)
            chunks.append(tokens[i][pids].to(dtype=torch.float32))
        flat = torch.cat(chunks, dim=0)[:max_patches]
    else:
        flat = tokens.reshape(-1, dim).to(dtype=torch.float32)
    x = flat.to(device=device, dtype=torch.float32) - spectrum.mu.to(device=device, dtype=torch.float32)
    c = min(context_dims, spectrum.dim)
    evals = spectrum.evals[:c].to(device=device, dtype=torch.float32).clamp_min(1e-8)
    evecs = spectrum.evecs[:, :c].to(device=device, dtype=torch.float32)
    ctx_basis = evecs / evals.pow(0.25)[None, :]
    q_mat, q_sc = quantize_int8_columns(ctx_basis)
    approx = torch.as_tensor(q_mat, device=device, dtype=torch.float32) * torch.as_tensor(q_sc, device=device, dtype=torch.float32)[None, :]
    z = x @ approx

    gen = torch.Generator(device=device).manual_seed(seed)
    k = min(n_centers, len(z))
    centers = z[torch.randperm(len(z), generator=gen, device=device)[:k]].clone()
    for _ in range(10):
        sums = torch.zeros_like(centers)
        counts = centers.new_zeros((k, 1))
        for blk in z.split(4096):
            ids = torch.cdist(blk, centers).argmin(dim=1)
            w = F.one_hot(ids, k).to(z.dtype)
            sums += w.T @ blk
            counts += w.sum(dim=0)[:, None]
        centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)
    return {
        "ctx_basis_q": q_mat,
        "ctx_basis_sc": q_sc,
        "ctx_centers": centers.cpu().numpy().astype(np.float16),
    }


def score_kmeans_context(
    tokens: torch.Tensor,
    mu: torch.Tensor,
    ctx_arrays: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute per-patch nearest-center distance map (N, H_p, W_p)."""
    n_imgs, n_patches, dim = tokens.shape
    side_p = int(round(math.sqrt(n_patches)))
    basis = (
        torch.as_tensor(ctx_arrays["ctx_basis_q"], device=device, dtype=torch.float32)
        * torch.as_tensor(ctx_arrays["ctx_basis_sc"], device=device, dtype=torch.float32)[None, :]
    )
    centers = torch.as_tensor(ctx_arrays["ctx_centers"], device=device, dtype=torch.float32)
    centers_sq = centers.square().sum(dim=1)
    chunks = []
    for start in range(0, n_imgs, batch_size):
        x = tokens[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        z = (x - mu) @ basis
        d2 = (z.square().sum(dim=1, keepdim=True) + centers_sq[None, :] - 2.0 * (z @ centers.T)).clamp_min(0.0)
        chunks.append(d2.amin(dim=1).sqrt().reshape(-1, side_p, side_p))
    return torch.cat(chunks, dim=0)


def fit_spatial_calibration(maps_ch: torch.Tensor, *, alpha: float = 0.16) -> np.ndarray:
    """Fit pooled + optional spatial (14x14) median/IQR calibration for (N, C, H, W) maps."""
    q = torch.quantile(maps_ch, maps_ch.new_tensor([0.50, 0.90]), dim=0)
    pooled = torch.quantile(maps_ch.transpose(0, 1).flatten(1), maps_ch.new_tensor([0.50, 0.90]), dim=1)
    if alpha <= 0.0:
        levels = pooled[:, :, None, None]
    else:
        location = F.adaptive_avg_pool2d(q, (14, 14))
        levels = alpha * location + (1.0 - alpha) * pooled[:, :, None, None]
    cal = torch.stack([levels[0], (levels[1] - levels[0]).clamp_min(1e-4)], dim=0)
    return cal.cpu().numpy().astype(np.float16)


def apply_calibration(maps_ch: torch.Tensor, cal_arr: np.ndarray, device: torch.device) -> torch.Tensor:
    cal = torch.as_tensor(cal_arr, device=device, dtype=torch.float32)
    if cal.shape[-2:] == (1, 1):
        center, spread = cal[0], cal[1]
    else:
        center, spread = F.interpolate(cal, maps_ch.shape[-2:], mode="bilinear", align_corners=False)
    return (maps_ch - center) / spread


def multi_quantile_map_score(heatmap: torch.Tensor) -> torch.Tensor:
    flat = heatmap.flatten(1)
    n_pix = flat.shape[1]
    k02 = max(1, round(n_pix * 0.002))
    k10 = max(1, round(n_pix * 0.010))
    k30 = max(1, round(n_pix * 0.030))
    return (
        0.55 * flat.topk(k02, dim=1).values.mean(1)
        + 0.30 * flat.topk(k10, dim=1).values.mean(1)
        + 0.15 * flat.topk(k30, dim=1).values.mean(1)
    )


def _fit_global_pca_branch(desc: torch.Tensor, k_keep: int, device: torch.device) -> dict[str, np.ndarray]:
    d = desc.to(device=device, dtype=torch.float32)
    mu = d.mean(dim=0)
    _, sv, vt = torch.linalg.svd(d - mu, full_matrices=False)
    k = min(k_keep, max(1, len(sv) - 1), d.shape[1] - 1)
    q, sc = quantize_int8_columns(vt[:k].T)
    return {"mu": mu.cpu().numpy().astype(np.float16), "q": q, "sc": sc}


def _eval_global_pca_branch(desc: torch.Tensor, branch: dict[str, np.ndarray], device: torch.device) -> torch.Tensor:
    x = desc.to(device=device, dtype=torch.float32)
    mu = torch.as_tensor(branch["mu"], device=device, dtype=torch.float32)
    u = (
        torch.as_tensor(branch["q"], device=device, dtype=torch.float32)
        * torch.as_tensor(branch["sc"], device=device, dtype=torch.float32)[None, :]
    )
    q_mat, _ = torch.linalg.qr(u, mode="reduced")
    z = x - mu
    resid = z - (z @ q_mat) @ q_mat.T
    return resid.square().sum(dim=-1).sqrt()


def run_v3_system_ablation_variant(
    spectra: list[PCASpectrum],
    build_tokens: list[torch.Tensor],
    cal_tokens: list[torch.Tensor],
    test_tokens: list[torch.Tensor],
    codec_cfg: SubspaceCodecConfig,
    device: torch.device,
    *,
    alpha: float | None = None,            # None = no standardization (raw residual); 0.0 = pooled; 0.16 = spatial
    use_context: bool = False,
    w_ctx: float = 0.18,
    use_blur: bool = True,
    blur_sigma: float = 4.0,
    global_mode: str = "none",             # none | deep_only | deep_early
    build_gd: torch.Tensor | None = None,
    cal_gd: torch.Tensor | None = None,
    test_gd: torch.Tensor | None = None,
    build_early: torch.Tensor | None = None,
    cal_early: torch.Tensor | None = None,
    test_early: torch.Tensor | None = None,
    subtract_head_from_budget: bool = True,
    out_size: tuple[int, int] = (224, 224),
) -> dict:
    """Run one system-level ablation cell with exact raw-byte accounting."""
    extra_arrays: dict[str, np.ndarray] = {}
    ctx_per_scale: list[dict[str, np.ndarray] | None] = [None] * len(spectra)
    if use_context:
        for s_i, (bt, sp) in enumerate(zip(build_tokens, spectra, strict=True)):
            ctx_arr = fit_kmeans_context(bt, sp, device, context_dims=48, n_centers=320, seed=0)
            ctx_per_scale[s_i] = ctx_arr
            for k, v in ctx_arr.items():
                extra_arrays[f"s{s_i}_{k}"] = v

    # Reserve exact calibration & global-head sizes upfront if budget-constrained
    g_deep = g_early = None
    if global_mode in ("deep_only", "deep_early") and build_gd is not None:
        g_deep = _fit_global_pca_branch(build_gd, 14, device)
        for k, v in g_deep.items():
            extra_arrays[f"gd_{k}"] = v
    if global_mode == "deep_early" and build_early is not None:
        g_early = _fit_global_pca_branch(build_early, 10, device)
        for k, v in g_early.items():
            extra_arrays[f"ge_{k}"] = v

    # Placeholder calibration array shapes so byte allocator subtracts exact cal bytes!
    if alpha is not None:
        c_ch = 2 if use_context else 1
        cal_hw = (1, 1) if alpha <= 0.0 else (14, 14)
        for s_i in range(len(spectra)):
            extra_arrays[f"s{s_i}_cal"] = np.zeros((2, c_ch, *cal_hw), dtype=np.float16)
    if global_mode != "none":
        extra_arrays["g_stats"] = np.zeros((9,), dtype=np.float32)

    pack_extras = extra_arrays if subtract_head_from_budget else None
    enc = encode_class_bank(spectra, codec_cfg, extra_arrays=pack_extras)
    loaded = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])

    # Compute calibration & test maps per scale
    cal_scale_maps = []
    test_scale_maps = []
    for s_i, (ct, tt, head) in enumerate(zip(cal_tokens, test_tokens, loaded["heads"], strict=True)):
        c_res = score_single_scale_tokens(ct, head, device).sqrt() if alpha is not None else score_single_scale_tokens(ct, head, device)
        t_res = score_single_scale_tokens(tt, head, device).sqrt() if alpha is not None else score_single_scale_tokens(tt, head, device)
        if use_context and ctx_per_scale[s_i] is not None:
            c_ctx = score_kmeans_context(ct, head["mu"], ctx_per_scale[s_i], device)
            t_ctx = score_kmeans_context(tt, head["mu"], ctx_per_scale[s_i], device)
            c_ch_map = torch.stack([c_res, c_ctx], dim=1)
            t_ch_map = torch.stack([t_res, t_ctx], dim=1)
        else:
            c_ch_map = c_res.unsqueeze(1)
            t_ch_map = t_res.unsqueeze(1)

        if alpha is not None:
            cal_arr = fit_spatial_calibration(c_ch_map, alpha=alpha)
            extra_arrays[f"s{s_i}_cal"] = cal_arr
            c_std = apply_calibration(c_ch_map, cal_arr, device)
            t_std = apply_calibration(t_ch_map, cal_arr, device)
            if use_context:
                c_comb = (1.0 - w_ctx) * c_std[:, 0] + w_ctx * c_std[:, 1]
                t_comb = (1.0 - w_ctx) * t_std[:, 0] + w_ctx * t_std[:, 1]
            else:
                c_comb, t_comb = c_std[:, 0], t_std[:, 0]
        else:
            c_comb, t_comb = c_ch_map[:, 0], t_ch_map[:, 0]

        c_up = F.interpolate(c_comb.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        t_up = F.interpolate(t_comb.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if use_blur and blur_sigma > 0.0:
            c_up = gaussian_blur_separable(c_up, k_size=3, sigma=blur_sigma)
            t_up = gaussian_blur_separable(t_up, k_size=3, sigma=blur_sigma)
        cal_scale_maps.append(c_up)
        test_scale_maps.append(t_up)

    sw = codec_cfg.scale_weights
    cal_hm = sum(w * m for w, m in zip(sw, cal_scale_maps, strict=True))
    test_hm = sum(w * m for w, m in zip(sw, test_scale_maps, strict=True))

    if global_mode == "none" or g_deep is None or cal_gd is None or test_gd is None:
        test_scores = mtop1p_score(test_hm, frac=0.01)
    else:
        cm = multi_quantile_map_score(cal_hm)
        tm = multi_quantile_map_score(test_hm)
        m50, m90 = torch.quantile(cm, cm.new_tensor([0.50, 0.90]))
        miqr = (m90 - m50).clamp_min(1e-3)
        zm = (tm - m50) / miqr

        cd = _eval_global_pca_branch(cal_gd, g_deep, device)
        td = _eval_global_pca_branch(test_gd, g_deep, device)
        d50, d90 = torch.quantile(cd, cd.new_tensor([0.50, 0.90]))
        zd = (td - d50) / (d90 - d50).clamp_min(1e-4)
        score = zm + 0.20 * F.softplus(zd - 0.50)

        if global_mode == "deep_early" and g_early is not None and cal_early is not None and test_early is not None:
            ce = _eval_global_pca_branch(cal_early, g_early, device)
            te = _eval_global_pca_branch(test_early, g_early, device)
            e50, e90 = torch.quantile(ce, ce.new_tensor([0.50, 0.90]))
            ze = (te - e50) / (e90 - e50).clamp_min(1e-4)
            score = score + 0.16 * F.softplus(ze - 0.50)
        test_scores = score

    # Compute exact total raw bytes including all active extra_arrays
    final_enc = encode_class_bank(spectra, codec_cfg, extra_arrays=extra_arrays if extra_arrays else None)
    return {
        "scores": test_scores,
        "maps": test_hm,
        "raw_bytes": final_enc["raw_bytes"],
        "zip_bytes": final_enc["zip_bytes"],
        "basis_only_bytes": final_enc["basis_only_bytes"],
        "head_bytes": sum(int(v.nbytes) for v in extra_arrays.values()),
        "feasible": final_enc["feasible"],
        "cols_per_scale": final_enc["cols_per_scale"],
        "sides_per_scale": final_enc["sides_per_scale"],
        "diagnostics": loaded["diagnostics"],
    }


def nested_subsample_indices(n_total: int, sizes: tuple[int, ...] = (256, 128, 64, 16), seed: int = 0) -> dict[int, np.ndarray]:
    """Fixed nested random permutation so smaller build sets are STRICT subsets of larger ones!

    Fixes Bug 1 (sel_128 non-nested intersection bug in run_4options_tournament.py).
    """
    perm = np.random.default_rng(seed).permutation(n_total)
    return {k: np.sort(perm[: min(k, n_total)]) for k in sizes}
