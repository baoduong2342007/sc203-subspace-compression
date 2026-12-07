"""V5 Breakthrough Mechanisms (training-free, normal-only, sub-256 KiB / sub-64 KiB):
1. Local 3x3 Neighborhood Context Aggregation (0 extra bytes)
2. Multi-Level Feature Pyramid: blocks (3,4) + (5..9) (0 extra bytes, same single-pass forward)
3. Self-Gating Spatial-Position Residual Head (~15.5 KiB, solves missing/swapped components)
4. Compact Context-Clustered Prototype Head (~6.1 KiB reusing U_pos basis)
5. Calibration-normalized ReLU-hinge fusion + Compact Global/Layout head
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sc203_bplus.features import (
    _early_descriptor,
    _global_descriptor,
    _load_views_pair,
    build_transform,
)
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    dct2_matrix,
    gaussian_blur_separable,
    mtop1p_score,
    quantize_int8_columns,
)

from exp_codecs_and_v4 import (
    _pack_signed_int4,
    _unpack_int4_to_int8_tensor,
    quantize_int4_mse_clip,
)


@torch.no_grad()
def extract_v5_features(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Single-pass GPU extraction returning:
    - b59_392, b59_784: blocks (5,6,7,8,9) average (V4 baseline)
    - pyr_392, pyr_784: 0.20*avg(3,4) + 0.80*avg(5,6,7,8,9) (multi-level pyramid)
    - gd_v2, early_desc: global descriptors from 392px pass
    All stored on CPU float16.
    """
    idx392 = [1, 3, 4, 5, 6, 7, 8, 9]  # early(1,3), mid_early(3,4), b59(5..9)
    idx784 = [3, 4, 5, 6, 7, 8, 9]

    tf392 = build_transform(392, preprocessing)
    tf784 = build_transform(784, preprocessing)

    out: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("b59_392", "b59_784", "pyr_392", "pyr_784", "gd_v2", "early_desc")
    }

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            pairs = list(pool.map(lambda p: _load_views_pair(p, tf392, tf784), chunk))
            b392 = torch.stack([x[0] for x in pairs], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            b784 = torch.stack([x[1] for x in pairs], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)

            lv392 = encoder.forward_intermediates(
                b392, indices=idx392, norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            toks392 = [t[0].float() for t in lv392]
            prefs392 = [F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in lv392]
            # idx392 positions: 0->b1, 1->b3, 2->b4, 3..7->b5..b9
            early392 = 0.5 * (toks392[0] + toks392[1])
            mid_early392 = 0.5 * (toks392[1] + toks392[2])
            b59_392 = sum(toks392[3:]) / 5.0
            pb59 = sum(prefs392[3:]) / 5.0
            pyr_392 = 0.20 * mid_early392 + 0.80 * b59_392

            out["b59_392"].append(b59_392.half().cpu())
            out["pyr_392"].append(pyr_392.half().cpu())
            out["gd_v2"].append(_global_descriptor(pb59, b59_392).half().cpu())
            out["early_desc"].append(_early_descriptor(early392).half().cpu())

            lv784 = encoder.forward_intermediates(
                b784, indices=idx784, norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True,
            )
            toks784 = [t.float() for t in lv784]
            # idx784 positions: 0->b3, 1->b4, 2..6->b5..b9
            mid_early784 = 0.5 * (toks784[0] + toks784[1])
            b59_784 = sum(toks784[2:]) / 5.0
            pyr_784 = 0.20 * mid_early784 + 0.80 * b59_784

            out["b59_784"].append(b59_784.half().cpu())
            out["pyr_784"].append(pyr_784.half().cpu())

    return {k: torch.cat(v, dim=0) for k, v in out.items()}


def apply_neighborhood_aggregation(tokens: torch.Tensor, alpha: float = 0.35) -> torch.Tensor:
    """Blend each patch token with its 3x3 spatial neighborhood average (0 extra bytes).

    tokens: (N, H*W, D) -> returns (N, H*W, D) float16 on CPU.
    """
    if alpha <= 0.0:
        return tokens
    n, n_p, d = tokens.shape
    s = int(round(math.sqrt(n_p)))
    if s * s != n_p:
        raise ValueError(f"Non-square patch grid: {n_p}")
    out_chunks = []
    for start in range(0, n, 32):
        x = tokens[start : start + 32].float().reshape(-1, s, s, d).permute(0, 3, 1, 2)  # (B, D, s, s)
        # Use replicate padding so image corners aren't diluted by zeros
        x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
        nb = F.avg_pool2d(x_pad, kernel_size=3, stride=1, padding=0)
        blended = (1.0 - alpha) * x + alpha * nb
        out_chunks.append(blended.permute(0, 2, 3, 1).reshape(-1, n_p, d).half().cpu())
    return torch.cat(out_chunks, dim=0)


# ---------------------------------------------------------------------------
# Self-Gating Spatial-Position Residual Head & Context-Clustered Prototype Head
# ---------------------------------------------------------------------------

def fit_pos_and_ctx_heads(
    spectrum_392: PCASpectrum,
    build_tokens_392: torch.Tensor,
    *,
    k_pos: int = 32,
    grid_size: int = 7,
    use_pos: bool = True,
    use_ctx: bool = True,
    n_ctx_centers: int = 192,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Fit shared top-k_pos projection (Left-DCT INT4) + 7x7 spatial mean/std + K=192 centroids.

    Byte footprint:
      - U_pos (768 x 32 Left-DCT INT4 + 32 FP16 scales): 384*32 + 64 = 12,352 B (~12.1 KiB)
      - 7x7 mu_grid (INT8 + 32 FP16 scales): 49*32 + 64 = 1,632 B
      - 7x7 inv_std_grid (UINT8 + 2 FP16 scalars): 49*32 + 4 = 1,572 B
      - 192x32 ctx centroids (INT8 + 32 FP16 scales): 192*32 + 64 = 6,208 B
    Total: ~15.5 KiB (pos only) or ~21.7 KiB (pos + ctx sharing U_pos)!
    """
    dev = device if device is not None else torch.device("cpu")
    dim = spectrum_392.dim
    k = min(k_pos, dim)
    u_top = spectrum_392.evecs[:, :k].to(device=dev, dtype=torch.float32)  # (D, k)
    c_d = dct2_matrix(dim, device=dev, dtype=torch.float32)
    v_top = c_d @ u_top
    u_pos_q, u_pos_sc = quantize_int4_mse_clip(v_top)

    # Reconstruct exact decoded U_pos on device so fitting matches inference coordinates!
    v_hat = _unpack_int4_to_int8_tensor(u_pos_q, dim, dev) * torch.as_tensor(u_pos_sc, device=dev, dtype=torch.float32)[None, :]
    u_pos_hat = c_d.T @ v_hat  # (D, k)
    mu = spectrum_392.mu.to(device=dev, dtype=torch.float32)

    extras: dict[str, np.ndarray] = {
        "pc_u_q": u_pos_q,
        "pc_u_s": u_pos_sc,
    }

    # Project all build 392px tokens in batches -> (N, 28, 28, k)
    n_imgs, n_p, _ = build_tokens_392.shape
    s_p = int(round(math.sqrt(n_p)))
    proj_list = []
    for start in range(0, n_imgs, 32):
        x = build_tokens_392[start : start + 32].to(device=dev, dtype=torch.float32)
        z = (x - mu[None, None, :]) @ u_pos_hat  # (B, 784, k)
        proj_list.append(z.cpu())
    z_all = torch.cat(proj_list, dim=0)  # (N, 784, k) CPU float32

    if use_pos:
        # Pool to grid_size x grid_size (7x7) -> (N, k, 7, 7)
        z_map = z_all.reshape(n_imgs, s_p, s_p, k).permute(0, 3, 1, 2).to(dev)
        z_grid = F.adaptive_avg_pool2d(z_map, (grid_size, grid_size))  # (N, k, 7, 7)
        pos_mu = z_grid.mean(dim=0)  # (k, 7, 7)
        pos_var = z_grid.var(dim=0, unbiased=True)  # (k, 7, 7)
        pos_std = pos_var.sqrt()
        # Spatial alignment ratio R^2_align = 1 - mean(within-pos var) / mean(total var across cells & imgs)
        total_var = float(z_grid.permute(1, 0, 2, 3).reshape(k, -1).var(dim=1, unbiased=True).mean().item())
        within_var = float(pos_var.mean().item())
        r2_align = float(max(0.0, min(1.0, 1.0 - within_var / max(total_var, 1e-8))))

        # Floor epsilon = 0.25 * median(pos_std) so ultra-constant background doesn't explode
        eps_floor = max(float(pos_std.median().item()) * 0.25, 1e-3)
        inv_std = 1.0 / (pos_std + eps_floor)  # (k, 7, 7)

        # Quantize pos_mu per channel (k,) as INT8
        mu_flat = pos_mu.reshape(k, -1).T  # (49, k)
        mu_q, mu_sc = quantize_int8_columns(mu_flat)

        # Quantize inv_std as UINT8 [min, max]
        inv_min = float(inv_std.min().item())
        inv_span = max(float(inv_std.max().item()) - inv_min, 1e-6)
        inv_q = ((inv_std - inv_min) / inv_span * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

        extras["pos_mu_q"] = mu_q
        extras["pos_mu_s"] = mu_sc
        extras["pos_inv_q"] = inv_q
        extras["pos_meta"] = np.array([inv_min, inv_span, float(grid_size), r2_align], dtype=np.float16)

    if use_ctx:
        # Subsample up to 32,768 projected patches for K-Means (deterministic seed=0)
        z_flat = z_all.reshape(-1, k)
        max_pool = min(32768, z_flat.shape[0])
        rng = torch.Generator(device="cpu").manual_seed(0)
        sel = torch.randperm(z_flat.shape[0], generator=rng)[:max_pool]
        pool_z = z_flat[sel].to(dev)
        kc = min(n_ctx_centers, pool_z.shape[0])
        centers = pool_z[torch.randperm(pool_z.shape[0], generator=torch.Generator(device=dev).manual_seed(0), device=dev)[:kc]].clone()
        for _ in range(12):
            sums = torch.zeros_like(centers)
            counts = centers.new_zeros((kc, 1))
            for blk in pool_z.split(4096):
                ids = torch.cdist(blk, centers).argmin(dim=1)
                w_oh = F.one_hot(ids, kc).to(pool_z.dtype)
                sums += w_oh.T @ blk
                counts += w_oh.sum(dim=0)[:, None]
            centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)

        # Store centers (kc, k) as INT8 per column (k scales)
        c_q, c_sc = quantize_int8_columns(centers)
        extras["ctx_c_q"] = c_q
        extras["ctx_c_s"] = c_sc

    return extras


def score_pos_and_ctx_maps(
    tokens_392: torch.Tensor,
    mu_392: torch.Tensor,
    extra_arrays: dict[str, np.ndarray],
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute upsampled positional residual map (N, H, W) and context prototype map (N, H, W)."""
    if "pc_u_q" not in extra_arrays:
        return None, None

    u_q = extra_arrays["pc_u_q"]
    u_s = extra_arrays["pc_u_s"]
    dim = int(mu_392.shape[0])
    k = int(u_s.shape[0])
    c_d = dct2_matrix(dim, device=device, dtype=torch.float32)
    v_hat = _unpack_int4_to_int8_tensor(u_q, dim, device) * torch.as_tensor(u_s, device=device, dtype=torch.float32)[None, :]
    u_pos_hat = c_d.T @ v_hat  # (D, k)

    has_pos = "pos_mu_q" in extra_arrays
    has_ctx = "ctx_c_q" in extra_arrays

    if has_pos:
        meta_f = extra_arrays["pos_meta"].astype(np.float32)
        inv_min, inv_span, gs_f = float(meta_f[0]), float(meta_f[1]), float(meta_f[2])
        gs = int(round(gs_f))
        mu_q = torch.as_tensor(extra_arrays["pos_mu_q"], device=device, dtype=torch.float32)
        mu_s = torch.as_tensor(extra_arrays["pos_mu_s"], device=device, dtype=torch.float32)
        pos_mu = (mu_q * mu_s[None, :]).T.reshape(1, k, gs, gs)  # (1, k, 7, 7)
        inv_q = torch.as_tensor(extra_arrays["pos_inv_q"], device=device, dtype=torch.float32)
        inv_std = (inv_min + (inv_q / 255.0) * inv_span).unsqueeze(0)  # (1, k, 7, 7)
        # Replicate-pad by 1 cell for fast 3x3 shift-tolerant min-match
        pos_mu_pad = F.pad(pos_mu, (1, 1, 1, 1), mode="replicate")
        inv_std_pad = F.pad(inv_std, (1, 1, 1, 1), mode="replicate")

    if has_ctx:
        c_q = torch.as_tensor(extra_arrays["ctx_c_q"], device=device, dtype=torch.float32)
        c_s = torch.as_tensor(extra_arrays["ctx_c_s"], device=device, dtype=torch.float32)
        centers = c_q * c_s[None, :]  # (kc, k)
        c_sq = centers.square().sum(dim=1)  # (kc,)

    n_imgs, n_p, _ = tokens_392.shape
    s_p = int(round(math.sqrt(n_p)))
    pos_chunks: list[torch.Tensor] = []
    ctx_chunks: list[torch.Tensor] = []

    for start in range(0, n_imgs, batch_size):
        x = tokens_392[start : start + batch_size].to(device=device, dtype=torch.float32)
        z = (x - mu_392[None, None, :]) @ u_pos_hat  # (B, 784, k)
        bsz = z.shape[0]
        if has_pos:
            z_map = z.reshape(bsz, s_p, s_p, k).permute(0, 3, 1, 2)  # (B, k, 28, 28)
            z_grid = F.adaptive_avg_pool2d(z_map, (gs, gs))  # (B, k, 7, 7)
            # 3x3 shift-tolerant min-match across neighboring template cells
            d_shifts = []
            for dr in range(3):
                for dc in range(3):
                    mu_sft = pos_mu_pad[:, :, dr : dr + gs, dc : dc + gs]
                    inv_sft = inv_std_pad[:, :, dr : dr + gs, dc : dc + gs]
                    d_shifts.append(((z_grid - mu_sft) * inv_sft).square().mean(dim=1))
            d_pos = torch.stack(d_shifts, dim=1).amin(dim=1)  # (B, 7, 7)
            d_pos_up = F.interpolate(d_pos.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            d_pos_up = gaussian_blur_separable(d_pos_up, k_size=3, sigma=4.0)
            pos_chunks.append(d_pos_up)
        if has_ctx:
            zf = z.reshape(-1, k)
            # ||z - c||^2 = ||z||^2 + ||c||^2 - 2 z c^T
            d2 = (zf.square().sum(dim=1, keepdim=True) + c_sq[None, :] - 2.0 * (zf @ centers.T)).clamp_min(0.0)
            min_d = d2.amin(dim=1).sqrt().reshape(bsz, s_p, s_p)
            d_ctx_up = F.interpolate(min_d.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            d_ctx_up = gaussian_blur_separable(d_ctx_up, k_size=3, sigma=4.0)
            ctx_chunks.append(d_ctx_up)

    pos_out = torch.cat(pos_chunks, dim=0) if has_pos else None
    ctx_out = torch.cat(ctx_chunks, dim=0) if has_ctx else None
    return pos_out, ctx_out


def calibrate_and_fuse_v5_maps(
    cal_base_maps: torch.Tensor,
    cal_pos_maps: torch.Tensor | None,
    cal_ctx_maps: torch.Tensor | None,
    *,
    r2_align: float = 1.0,
    w_pos: float = 0.35,
    w_ctx: float = 0.20,
) -> np.ndarray:
    """Fit pixel-level calibration stats (median & IQR) strictly on normal calibration split."""
    b50 = float(torch.quantile(cal_base_maps.flatten(), 0.50).item())
    b90 = float(torch.quantile(cal_base_maps.flatten(), 0.90).item())
    biqr = max(b90 - b50, 1e-4)

    if cal_pos_maps is not None:
        p50 = float(torch.quantile(cal_pos_maps.flatten(), 0.50).item())
        p90 = float(torch.quantile(cal_pos_maps.flatten(), 0.90).item())
        piqr = max(p90 - p50, 1e-4)
        # Auto-gate positional head using build-normal R^2_align
        gate = float(np.clip((r2_align - 0.55) / 0.25, 0.0, 1.0))
        w_pos_eff = w_pos * gate
    else:
        p50, piqr, w_pos_eff = 0.0, 1.0, 0.0

    if cal_ctx_maps is not None:
        c50 = float(torch.quantile(cal_ctx_maps.flatten(), 0.50).item())
        c90 = float(torch.quantile(cal_ctx_maps.flatten(), 0.90).item())
        ciqr = max(c90 - c50, 1e-4)
    else:
        c50, ciqr, w_ctx = 0.0, 1.0, 0.0

    return np.array([b50, biqr, p50, piqr, w_pos_eff, c50, ciqr, w_ctx], dtype=np.float32)


def apply_v5_map_fusion(
    base_maps: torch.Tensor,
    pos_maps: torch.Tensor | None,
    ctx_maps: torch.Tensor | None,
    fusion_stats: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    b50, biqr, p50, piqr, w_pos, c50, ciqr, w_ctx = (float(v) for v in fusion_stats.astype(np.float32))
    out = (base_maps.float() - b50) / biqr
    if pos_maps is not None and w_pos > 0.0:
        z_pos = (pos_maps.float() - p50) / piqr
        out = out + w_pos * F.relu(z_pos - 2.0)
    if ctx_maps is not None and w_ctx > 0.0:
        z_ctx = (ctx_maps.float() - c50) / ciqr
        out = out + w_ctx * F.relu(z_ctx - 1.5)
    return mtop1p_score(out, frac=0.01), out
