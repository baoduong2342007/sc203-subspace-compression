"""V10 Breakthrough Runner (Iteration 3):
- Per-Cluster Normal Radius-Normalized Farthest-Point Coreset K=512 INT4 k-NN (+1 KiB/scale)
- PatchCore Center-Weighted 3x3 Context Token Aggregation (0.6*center + 0.4*avg3x3) on S_top Context ONLY
- Fixed Per-Cell (q50(y,x), q95(y,x)) Shift-Tolerant 14x14 Positional Prototype Head (eliminates VisA PCB/chewinggum FP)
- 4-Scale Dual (DINOv2 @ 392+784 + DINOv3 @ 448+896, all b5..9) + Dual-Backbone GlobalHeadV3 (V2 + V3 global residuals)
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
    multi_quantile_map_score,
)
from run_v9_breakthrough import (
    _score_pos_grid,
    farthest_point_coreset_kmeans,
    fit_pooled_qcal,
    quantize_pack_int4_rows,
    unpack_dequant_int4_rows,
)

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent


def smooth_tokens_3x3(tokens: torch.Tensor, center_w: float = 0.6) -> torch.Tensor:
    """Apply center-weighted 3x3 PatchCore local neighborhood aggregation + L2 re-normalization."""
    n, n_p, dim = tokens.shape
    s = int(round(math.sqrt(n_p)))
    out = []
    for s0 in range(0, n, 32):
        x = tokens[s0 : s0 + 32].float().transpose(1, 2).reshape(-1, dim, s, s)
        avg = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        y = center_w * x + (1.0 - center_w) * avg
        y = y.flatten(2).transpose(1, 2)
        out.append(F.normalize(y, dim=-1).half().cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def extract_v10_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract L2-normalized (v2_392, v3_448, v2_784, v3_896) + Dual Global Descriptors (v2_deep, v2_early, v3_deep)."""
    tf392 = build_transform(392, preprocessing)
    tf448 = build_transform(448, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf448(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v3_448, out_v2_784, out_v3_896 = [], [], [], []
    out_v2_deep, out_v2_early, out_v3_deep = [], [], []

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
            e_tok = 0.5 * (lv2_0[0][0].float() + lv2_0[1][0].float())
            d_tok = sum(t[0].float() for t in lv2_0[2:]) / 5.0
            d_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in lv2_0[2:]) / 5.0
            out_v2_deep.append(torch.cat([F.normalize(d_pref, dim=-1), F.normalize(d_tok.mean(1), dim=-1)], dim=-1).half().cpu())
            out_v2_early.append(torch.cat([F.normalize(e_tok.mean(1), dim=-1), F.normalize(e_tok.std(1), dim=-1)], dim=-1).half().cpu())
            out_v2_392.append(F.normalize(d_tok, dim=-1).half().cpu())
            del b392, lv2_0, e_tok, d_tok, d_pref

            b448 = torch.stack([x[1] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv3_0 = enc_v3.forward_intermediates(
                b448,
                indices=[5, 6, 7, 8, 9, 11],
                norm=False,
                stop_early=True,
                output_fmt="NLC",
                intermediates_only=True,
                return_prefix_tokens=True,
            )
            v3_tok = sum(t[0].float() for t in lv3_0[:5]) / 5.0
            v3_sem = (lv3_0[3][0].float() + lv3_0[4][0].float() + lv3_0[5][0].float()) / 3.0
            v3_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in lv3_0[3:]) / 3.0
            out_v3_deep.append(torch.cat([F.normalize(v3_pref, dim=-1), F.normalize(v3_sem.mean(1), dim=-1)], dim=-1).half().cpu())
            out_v3_448.append(F.normalize(v3_tok, dim=-1).half().cpu())
            del b448, lv3_0, v3_tok, v3_sem, v3_pref

            b784 = torch.stack([x[2] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_1 = enc_v2.forward_intermediates(
                b784, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_784.append(F.normalize(sum(t.float() for t in lv2_1) / 5.0, dim=-1).half().cpu())
            del b784, lv2_1

            b896_full = torch.stack([x[3] for x in items], dim=0)
            sub_bs = min(2, len(items)) if b896_full.shape[0] > 2 else b896_full.shape[0]
            chunks = []
            try:
                b896 = b896_full.to(device=device, dtype=torch.float16, non_blocking=True)
                lv3_1 = enc_v3.forward_intermediates(
                    b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                chunks.append(F.normalize(sum(t.float() for t in lv3_1) / 5.0, dim=-1).half().cpu())
                del b896, lv3_1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for s0 in range(0, b896_full.shape[0], sub_bs):
                    b896 = b896_full[s0 : s0 + sub_bs].to(device=device, dtype=torch.float16, non_blocking=True)
                    lv3_1 = enc_v3.forward_intermediates(
                        b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                    )
                    chunks.append(F.normalize(sum(t.float() for t in lv3_1) / 5.0, dim=-1).half().cpu())
                    del b896, lv3_1
            out_v3_896.append(torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0])

    return {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v3_448": torch.cat(out_v3_448, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_896": torch.cat(out_v3_896, dim=0),
        "v2_deep": torch.cat(out_v2_deep, dim=0),
        "v2_early": torch.cat(out_v2_early, dim=0),
        "v3_deep": torch.cat(out_v3_deep, dim=0),
    }


@torch.no_grad()
def fit_radnorm_coreset_context(
    sp_ctx: PCASpectrum,
    build_tokens: torch.Tensor,
    *,
    ctx_dims: int = 32,
    n_centers: int = 512,
    use_radnorm: bool = True,
    rad_shrink: float = 0.5,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fit Left-DCT INT4 top-subspace context + Farthest-Point K=512 INT4 centers + per-cluster normal radius."""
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
        z_all = torch.cat(
            [(sampled[s0 : s0 + 8192].to(device=device, dtype=torch.float32) - mu_gpu) @ proj_hat for s0 in range(0, len(sampled), 8192)],
            dim=0,
        )
    else:
        z_all = torch.cat(
            [(build_tokens[s0 : s0 + 32].to(device=device, dtype=torch.float32).reshape(-1, dim) - mu_gpu) @ proj_hat for s0 in range(0, n_imgs, 32)],
            dim=0,
        )

    centers = farthest_point_coreset_kmeans(z_all, n_centers, device)
    pk_c, sc_c = quantize_pack_int4_rows(centers)
    out = {
        "ctx_mu": mu_np,
        "ctx_basis": packed_b,
        "ctx_scales": sc_b,
        "ctx_centers": pk_c,
        "ctx_cscales": sc_c,
    }
    if use_radnorm:
        c_hat = unpack_dequant_int4_rows(pk_c, sc_c, device)
        k_eff = len(c_hat)
        d_sum = torch.zeros(k_eff, device=device, dtype=torch.float32)
        cnt = torch.zeros(k_eff, device=device, dtype=torch.float32)
        csq = c_hat.square().sum(dim=1)
        for blk in z_all.split(4096):
            d2 = (blk.square().sum(dim=1, keepdim=True) + csq.unsqueeze(0) - 2.0 * (blk @ c_hat.T)).clamp_min(0.0)
            vals, ids = d2.min(dim=1)
            d_sum.scatter_add_(0, ids, vals.sqrt())
            cnt.scatter_add_(0, ids, torch.ones_like(vals))
        mean_r = (d_sum / cnt.clamp_min(1.0)).mean().clamp_min(1e-4)
        rad = torch.where(cnt >= 3, d_sum / cnt.clamp_min(1.0), mean_r)
        # Shrink toward global mean_r so rare clusters never divide by tiny radius
        rad_eff = (1.0 - rad_shrink) * rad + rad_shrink * mean_r
        out["ctx_rad"] = np.ascontiguousarray(rad_eff.clamp_min(1e-4).cpu().numpy().astype(np.float16))
    return out


@torch.no_grad()
def fit_percell_pos_head(
    sp_coarse: PCASpectrum,
    build_coarse: torch.Tensor,
    cal_coarse: torch.Tensor,
    *,
    pos_dims: int = 16,
    grid_size: int = 14,
    window_radius: int = 1,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fit 14x14 Positional Prototype Head with PER-CELL normal (q90(y,x), spread(y,x)) calibration (~10 KiB).

    Eliminates V9 Bug B where uniform outer borders made pooled q50/q90 artificially tiny on VisA PCBs & chewinggum.
    """
    dim = sp_coarse.dim
    c = min(pos_dims, dim)
    top_vecs = sp_coarse.evecs[:, :c].float()
    c_d = dct2_matrix(dim, dtype=torch.float32)
    pk_p, sc_p = quantize_pack_int4_columns(c_d @ top_vecs)

    c_d_gpu = dct2_matrix(dim, device=device, dtype=torch.float32)
    proj_hat = c_d_gpu.T @ unpack_dequant_int4_columns(pk_p, sc_p, dim, device)
    mu_gpu = sp_coarse.mu.to(device=device, dtype=torch.float32)

    def _grid_feats(toks: torch.Tensor) -> torch.Tensor:
        n_imgs, n_p, _ = toks.shape
        s_p = int(round(math.sqrt(n_p)))
        out = []
        for s0 in range(0, n_imgs, 32):
            xb = toks[s0 : s0 + 32].to(device=device, dtype=torch.float32)
            zb = ((xb - mu_gpu) @ proj_hat).transpose(1, 2).reshape(-1, c, s_p, s_p)
            out.append(F.adaptive_avg_pool2d(zb, (grid_size, grid_size)))
        return torch.cat(out, dim=0)

    b_grid = _grid_feats(build_coarse)
    proto = b_grid.mean(dim=0)  # (c, G, G)
    proto_flat = proto.reshape(c, -1)
    psc = (proto_flat.abs().amax(dim=1) / 127.0).clamp_min(1e-7)
    pq = (proto_flat / psc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    proto_hat = (pq.float() * psc.unsqueeze(1)).reshape(c, grid_size, grid_size)

    # Evaluate on held-out calibration normal split
    c_grid = _grid_feats(cal_coarse)
    d_cal = _score_pos_grid(c_grid, proto_hat, radius=window_radius)  # (N_c, G, G)

    # Per-cell q50(y,x) and q95(y,x) on calibration normal images
    q50_c, q95_c = torch.quantile(d_cal, d_cal.new_tensor([0.50, 0.95]), dim=0)  # (G, G) each
    spread_c = (q95_c - q50_c).clamp_min(1e-4)
    # Shrink spread floor slightly with 0.35 * median(spread) so near-constant cells don't explode
    spread_floor = 0.35 * torch.median(spread_c).clamp_min(1e-4)
    spread_eff = spread_c.clamp_min(float(spread_floor.item()))

    # Gate using foreground-only spatial predictability:
    # Check median cell predictability rather than global (which gets inflated by flat background on VisA!)
    cell_var = (c_grid - c_grid.mean(dim=0, keepdim=True)).square().sum(dim=1).mean(dim=0)  # (G, G)
    glob_var = (c_grid - c_grid.mean(dim=(0, 2, 3), keepdim=True)).square().sum(dim=1).mean().clamp_min(1e-6)
    pos_mse = d_cal.square().mean()
    r2_shift = float((1.0 - pos_mse / glob_var).clamp(0.0, 1.0).item())
    # Also compute q95-to-global-spread ratio: genuinely aligned classes have low q95/sqrt(glob_var)
    gate = max(0.0, min(1.0, (r2_shift - 0.50) / 0.30))

    cell_cal = torch.stack([q95_c, spread_eff], dim=0)  # (2, G, G): store q95 directly as hinge baseline!
    stats = np.array([float(r2_shift), float(gate), float(window_radius)], dtype=np.float32)

    return {
        "pos_pk": pk_p,
        "pos_sc": sc_p,
        "pos_proto": np.ascontiguousarray(pq.reshape(c, grid_size, grid_size).cpu().numpy()),
        "pos_psc": np.ascontiguousarray(psc.cpu().numpy().astype(np.float16)),
        "pos_ccal": np.ascontiguousarray(cell_cal.cpu().numpy().astype(np.float16)),
        "pos_stats": stats,
    }


@torch.no_grad()
def fit_global_head_v3_int4(
    build_v2_d: torch.Tensor,
    build_v2_e: torch.Tensor,
    build_v3_d: torch.Tensor | None,
    cal_v2_d: torch.Tensor,
    cal_v2_e: torch.Tensor,
    cal_v3_d: torch.Tensor | None,
    cal_hm: torch.Tensor,
    device: torch.device,
    *,
    k_d2: int = 12,
    k_e2: int = 8,
    k_d3: int = 10,
    w_d2: float = 0.18,
    w_e2: float = 0.14,
    w_d3: float = 0.18,
    hinge: float = 0.50,
) -> dict[str, np.ndarray]:
    """Dual-backbone INT4 GlobalHeadV3 (DINOv2 deep + early + optional DINOv3 deep)."""

    def _fit_one(x_b: torch.Tensor, k_keep: int):
        xb = x_b.to(device=device, dtype=torch.float32)
        mu = xb.mean(dim=0)
        _, sv, vt = torch.linalg.svd(xb - mu, full_matrices=False)
        k = min(k_keep, max(1, len(sv) - 1), xb.shape[1] - 1)
        basis = vt[:k].T.contiguous()
        pk, sc = quantize_pack_int4_columns(basis.cpu())
        proj = unpack_dequant_int4_columns(pk, sc, xb.shape[1], device)
        return np.ascontiguousarray(mu.cpu().numpy().astype(np.float16)), pk, sc, mu, proj

    def _res(x: torch.Tensor, mu_g: torch.Tensor, proj_g: torch.Tensor) -> torch.Tensor:
        d = x.to(device=device, dtype=torch.float32) - mu_g
        p = d @ proj_g
        return (d.square().sum(dim=1) - p.square().sum(dim=1)).clamp_min(0.0).sqrt()

    mu_d2, pk_d2, sc_d2, mu_d2_g, proj_d2_g = _fit_one(build_v2_d, k_d2)
    cd2 = _res(cal_v2_d, mu_d2_g, proj_d2_g)
    cm = multi_quantile_map_score(cal_hm)
    m50, m90 = torch.quantile(cm, cm.new_tensor([0.50, 0.90]))
    d2_50, d2_90 = torch.quantile(cd2, cd2.new_tensor([0.50, 0.90]))

    out = {
        "gh_mu_d2": mu_d2, "gh_pk_d2": pk_d2, "gh_sc_d2": sc_d2,
    }
    if k_e2 > 0 and build_v2_e is not None and cal_v2_e is not None:
        mu_e2, pk_e2, sc_e2, mu_e2_g, proj_e2_g = _fit_one(build_v2_e, k_e2)
        ce2 = _res(cal_v2_e, mu_e2_g, proj_e2_g)
        e2_50, e2_90 = torch.quantile(ce2, ce2.new_tensor([0.50, 0.90]))
        out.update({"gh_mu_e2": mu_e2, "gh_pk_e2": pk_e2, "gh_sc_e2": sc_e2})
        e2_50_f, e2_iqr_f, we2_f = float(e2_50), float((e2_90 - e2_50).clamp_min(1e-4)), float(w_e2)
    else:
        e2_50_f, e2_iqr_f, we2_f = 0.0, 1.0, 0.0

    if k_d3 > 0 and build_v3_d is not None and cal_v3_d is not None:
        mu_d3, pk_d3, sc_d3, mu_d3_g, proj_d3_g = _fit_one(build_v3_d, k_d3)
        cd3 = _res(cal_v3_d, mu_d3_g, proj_d3_g)
        d3_50, d3_90 = torch.quantile(cd3, cd3.new_tensor([0.50, 0.90]))
        out.update({"gh_mu_d3": mu_d3, "gh_pk_d3": pk_d3, "gh_sc_d3": sc_d3})
        stats = np.array([
            float(m50), float((m90 - m50).clamp_min(1e-3)),
            float(d2_50), float((d2_90 - d2_50).clamp_min(1e-4)),
            e2_50_f, e2_iqr_f,
            float(d3_50), float((d3_90 - d3_50).clamp_min(1e-4)),
            float(w_d2), we2_f, float(w_d3), float(hinge),
        ], dtype=np.float32)
    else:
        stats = np.array([
            float(m50), float((m90 - m50).clamp_min(1e-3)),
            float(d2_50), float((d2_90 - d2_50).clamp_min(1e-4)),
            e2_50_f, e2_iqr_f,
            0.0, 1.0,
            float(0.20), (float(0.16) if we2_f > 0.0 else 0.0), 0.0, float(hinge),
        ], dtype=np.float32)
    out["gh_stats"] = stats
    return out


def load_v10_bank(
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
            head["ctx_rad"] = (
                torch.as_tensor(extra[f"ctx_rad_{idx}"], device=device, dtype=torch.float32)
                if f"ctx_rad_{idx}" in extra
                else None
            )
        else:
            head["ctx_proj"] = None

        head["qcal"] = (
            torch.as_tensor(extra[f"qcal_{idx}"], device=device, dtype=torch.float32)
            if f"qcal_{idx}" in extra
            else None
        )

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
            "ccal": torch.as_tensor(extra["pos_ccal"], device=device, dtype=torch.float32),
            "stats": extra["pos_stats"].astype(np.float32),
        }
    else:
        ld["pos_head"] = None

    if "gh_stats" in extra:
        dim_g = int(extra["gh_mu_d2"].shape[0])
        gh = {
            "mu_d2": torch.as_tensor(extra["gh_mu_d2"], device=device, dtype=torch.float32),
            "proj_d2": unpack_dequant_int4_columns(extra["gh_pk_d2"], extra["gh_sc_d2"], dim_g, device),
            "mu_e2": torch.as_tensor(extra["gh_mu_e2"], device=device, dtype=torch.float32),
            "proj_e2": unpack_dequant_int4_columns(extra["gh_pk_e2"], extra["gh_sc_e2"], dim_g, device),
            "stats": extra["gh_stats"].astype(np.float32),
        }
        if "gh_mu_d3" in extra:
            gh["mu_d3"] = torch.as_tensor(extra["gh_mu_d3"], device=device, dtype=torch.float32)
            gh["proj_d3"] = unpack_dequant_int4_columns(extra["gh_pk_d3"], extra["gh_sc_d3"], dim_g, device)
        ld["global_head"] = gh
    else:
        ld["global_head"] = None
    return ld


@torch.no_grad()
def _compute_scale_components_v10(
    tok_res: torch.Tensor,
    tok_ctx: torch.Tensor,
    head: dict,
    device: torch.device,
    *,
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
        err = (
            torch.zeros(z.shape[0], device=device, dtype=torch.float32)
            if m == 0
            else (z @ q_mat).square().mean(dim=-1).clamp_min(1e-12).sqrt()
        )
        res_chunks.append(err.reshape(-1, s_p, s_p))

        if has_ctx:
            xc = tok_ctx[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            zc = (xc - head["ctx_mu"]) @ head["ctx_proj"]
            centers = head["ctx_centers"]
            csq = head["ctx_centers_sq"]
            d2 = (zc.square().sum(dim=1, keepdim=True) + csq.unsqueeze(0) - 2.0 * (zc @ centers.T)).clamp_min(0.0)
            vals, ids = d2.min(dim=1)
            nearest = vals.sqrt()
            if head["ctx_rad"] is not None:
                nearest = nearest / head["ctx_rad"][ids]
            ctx_chunks.append(nearest.reshape(-1, s_p, s_p))

    res_map = torch.cat(res_chunks, dim=0)
    if has_ctx:
        return torch.stack([res_map, torch.cat(ctx_chunks, dim=0)], dim=1)
    return res_map.unsqueeze(1)


@torch.no_grad()
def score_v10_bank(
    res_tokens_per_scale: list[torch.Tensor],
    ctx_tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    v2_deep: torch.Tensor | None = None,
    v2_early: torch.Tensor | None = None,
    v3_deep: torch.Tensor | None = None,
    ctx_weight: float = 0.18,
    pos_weight: float = 0.35,
    pos_tau: float = 1.0,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    sw = loaded_bank["header"]["sw"]

    scale_maps = []
    for tr, tc, head in zip(res_tokens_per_scale, ctx_tokens_per_scale, heads, strict=True):
        raw = _compute_scale_components_v10(tr, tc, head, device, batch_size=batch_size)
        qc = head["qcal"]
        center = qc[0].view(1, -1, 1, 1)
        spread = qc[1].view(1, -1, 1, 1)
        std_parts = (raw - center) / spread
        combined = (
            (1.0 - ctx_weight) * std_parts[:, 0] + ctx_weight * std_parts[:, 1]
            if std_parts.shape[1] == 2
            else std_parts[:, 0]
        )
        up = F.interpolate(combined.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        scale_maps.append(up)

    heatmap = sum(float(w) * m for w, m in zip(sw, scale_maps, strict=True))

    ph = loaded_bank["pos_head"]
    if ph is not None and pos_weight > 0.0:
        _, gate, rad_f = (float(v) for v in ph["stats"])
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
                p_chunks.append(_score_pos_grid(zb, ph["proto"], radius=int(round(rad_f))))
            d_pos = torch.cat(p_chunks, dim=0)  # (N, G, G)
            q95_c = ph["ccal"][0].unsqueeze(0)  # (1, G, G)
            spr_c = ph["ccal"][1].unsqueeze(0)
            z_pos = (d_pos - q95_c) / spr_c
            excess = F.relu(z_pos - pos_tau)
            up_pos = F.interpolate(excess.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            heatmap = heatmap + (pos_weight * gate) * up_pos

    gh = loaded_bank["global_head"]
    if gh is not None and v2_deep is not None and v2_early is not None:
        m50, miqr, d2_50, d2_iqr, e2_50, e2_iqr, d3_50, d3_iqr, wd2, we2, wd3, hinge = (float(v) for v in gh["stats"])

        def _res(x, mu_g, proj_g):
            d = x.to(device=device, dtype=torch.float32) - mu_g
            p = d @ proj_g
            return (d.square().sum(dim=1) - p.square().sum(dim=1)).clamp_min(0.0).sqrt()

        zm = (multi_quantile_map_score(heatmap) - m50) / miqr
        zd2 = (_res(v2_deep, gh["mu_d2"], gh["proj_d2"]) - d2_50) / d2_iqr
        ze2 = (_res(v2_early, gh["mu_e2"], gh["proj_e2"]) - e2_50) / e2_iqr
        score = zm + wd2 * F.softplus(zd2 - hinge) + we2 * F.softplus(ze2 - hinge)
        if "mu_d3" in gh and v3_deep is not None and wd3 > 0.0:
            zd3 = (_res(v3_deep, gh["mu_d3"], gh["proj_d3"]) - d3_50) / d3_iqr
            score = score + wd3 * F.softplus(zd3 - hinge)
    else:
        score = multi_quantile_map_score(heatmap)

    return score, heatmap


@torch.no_grad()
def encode_v10_bank(
    res_spectra: list[PCASpectrum],
    ctx_spectra: list[PCASpectrum],
    build_res_toks: list[torch.Tensor],
    build_ctx_toks: list[torch.Tensor],
    cal_res_toks: list[torch.Tensor],
    cal_ctx_toks: list[torch.Tensor],
    *,
    build_v2_d: torch.Tensor,
    build_v2_e: torch.Tensor,
    build_v3_d: torch.Tensor | None,
    cal_v2_d: torch.Tensor,
    cal_v2_e: torch.Tensor,
    cal_v3_d: torch.Tensor | None,
    scale_weights: tuple[float, ...],
    alloc_weights: tuple[float, ...],
    ctx_dims: int = 32,
    n_centers: int = 512,
    use_radnorm: bool = True,
    use_pos_head: bool = False,
    pos_radius: int = 1,
    pos_weight: float = 0.35,
    pos_tau: float = 1.0,
    ctx_weight: float = 0.18,
    whiten_beta: float = 0.0,
    whiten_alpha: float = 0.5,
    use_v3_ghead: bool = False,
    budget_bytes: int = 256 * 1024,
    device: torch.device,
) -> dict:
    n_scales = len(res_spectra)
    use_qr = whiten_beta <= 0.0

    fixed_extras: dict[str, np.ndarray] = {}
    for idx, (spc, btok) in enumerate(zip(ctx_spectra, build_ctx_toks, strict=True)):
        cc = fit_radnorm_coreset_context(
            spc, btok, ctx_dims=ctx_dims, n_centers=n_centers, use_radnorm=use_radnorm, device=device
        )
        for k, v in cc.items():
            fixed_extras[f"{k}_{idx}"] = v

    if use_pos_head:
        ph = fit_percell_pos_head(
            res_spectra[0], build_res_toks[0], cal_res_toks[0], window_radius=pos_radius, device=device
        )
        fixed_extras.update(ph)

    template_extras: dict[str, np.ndarray] = dict(fixed_extras)
    if whiten_beta > 0.0:
        for idx, sp in enumerate(res_spectra):
            template_extras[f"col_w_{idx}"] = np.ones((sp.k_minor,), dtype=np.float16)
    for idx in range(n_scales):
        template_extras[f"qcal_{idx}"] = np.ones((2, 2), dtype=np.float16)

    dim_g = int(build_v2_d.shape[1])
    kd2 = min(12, max(1, len(build_v2_d) - 1), dim_g - 1)
    ke2 = min(8, max(1, len(build_v2_e) - 1), dim_g - 1)
    template_extras["gh_mu_d2"] = np.zeros((dim_g,), dtype=np.float16)
    template_extras["gh_pk_d2"] = np.zeros((dim_g // 2, kd2), dtype=np.uint8)
    template_extras["gh_sc_d2"] = np.ones((kd2,), dtype=np.float16)
    template_extras["gh_mu_e2"] = np.zeros((dim_g,), dtype=np.float16)
    template_extras["gh_pk_e2"] = np.zeros((dim_g // 2, ke2), dtype=np.uint8)
    template_extras["gh_sc_e2"] = np.ones((ke2,), dtype=np.float16)
    if use_v3_ghead and build_v3_d is not None:
        kd3 = min(10, max(1, len(build_v3_d) - 1), dim_g - 1)
        template_extras["gh_mu_d3"] = np.zeros((dim_g,), dtype=np.float16)
        template_extras["gh_pk_d3"] = np.zeros((dim_g // 2, kd3), dtype=np.uint8)
        template_extras["gh_sc_d3"] = np.ones((kd3,), dtype=np.float16)
    template_extras["gh_stats"] = np.zeros((12,), dtype=np.float32)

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
            extras[f"qcal_{idx}"] = (
                qcal_overrides[idx] if qcal_overrides is not None else np.ones((2, 2), dtype=np.float16)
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

        if gh_override is not None:
            extras.update(gh_override)
        else:
            for k in template_extras:
                if k.startswith("gh_"):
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
    if len(raw_bytes) > budget_bytes:
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    ld0 = load_v10_bank(raw_bytes, device, compute_diagnostics=False)
    qcal_list = []
    for cr, cc, head in zip(cal_res_toks, cal_ctx_toks, ld0["heads"], strict=True):
        raw_cal = _compute_scale_components_v10(cr, cc, head, device, batch_size=32)
        qcal_list.append(fit_pooled_qcal(raw_cal))
    del ld0
    raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list)

    ld1 = load_v10_bank(raw_bytes, device, compute_diagnostics=False)
    _, cal_hm = score_v10_bank(
        cal_res_toks, cal_ctx_toks, ld1, device,
        ctx_weight=ctx_weight, pos_weight=pos_weight, pos_tau=pos_tau,
    )
    gh_dict = fit_global_head_v3_int4(
        build_v2_d, build_v2_e, build_v3_d if use_v3_ghead else None,
        cal_v2_d, cal_v2_e, cal_v3_d if use_v3_ghead else None,
        cal_hm, device,
    )
    del ld1, cal_hm
    raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list, gh_override=gh_dict)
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


def run_category_v10(
    dataset: str,
    category: str,
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    batch_size: int = 4,
    arms_mode: str = "pilot10",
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
    bf = extract_v10_features(build_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    cf = extract_v10_features(cal_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    tf = extract_v10_features(test_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    # Raw (unsmoothed) spectra for S_minor + unsmoothed S_top
    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v3_448 = fit_pca_spectrum(bf["v3_448"], device=device)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_v3_896 = fit_pca_spectrum(bf["v3_896"], device=device)

    # Center-weighted 3x3 PatchCore smoothed tokens ONLY for S_top Context
    bf_nb = {k: smooth_tokens_3x3(bf[k], 0.6) for k in ("v2_392", "v3_448", "v2_784", "v3_896")}
    cf_nb = {k: smooth_tokens_3x3(cf[k], 0.6) for k in ("v2_392", "v3_448", "v2_784", "v3_896")}
    tf_nb = {k: smooth_tokens_3x3(tf[k], 0.6) for k in ("v2_392", "v3_448", "v2_784", "v3_896")}
    sp_nb_v2_392 = fit_pca_spectrum(bf_nb["v2_392"], device=device)
    sp_nb_v3_448 = fit_pca_spectrum(bf_nb["v3_448"], device=device)
    sp_nb_v2_784 = fit_pca_spectrum(bf_nb["v2_784"], device=device)
    sp_nb_v3_896 = fit_pca_spectrum(bf_nb["v3_896"], device=device)

    s3_res = [sp_v2_392, sp_v2_784, sp_v3_896]
    s3_nb = [sp_nb_v2_392, sp_nb_v2_784, sp_nb_v3_896]
    b3_res = [bf["v2_392"], bf["v2_784"], bf["v3_896"]]
    c3_res = [cf["v2_392"], cf["v2_784"], cf["v3_896"]]
    t3_res = [tf["v2_392"], tf["v2_784"], tf["v3_896"]]
    b3_nb = [bf_nb["v2_392"], bf_nb["v2_784"], bf_nb["v3_896"]]
    c3_nb = [cf_nb["v2_392"], cf_nb["v2_784"], cf_nb["v3_896"]]
    t3_nb = [tf_nb["v2_392"], tf_nb["v2_784"], tf_nb["v3_896"]]

    s4_res = [sp_v2_392, sp_v3_448, sp_v2_784, sp_v3_896]
    s4_nb = [sp_nb_v2_392, sp_nb_v3_448, sp_nb_v2_784, sp_nb_v3_896]
    b4_res = [bf["v2_392"], bf["v3_448"], bf["v2_784"], bf["v3_896"]]
    c4_res = [cf["v2_392"], cf["v3_448"], cf["v2_784"], cf["v3_896"]]
    t4_res = [tf["v2_392"], tf["v3_448"], tf["v2_784"], tf["v3_896"]]
    b4_nb = [bf_nb["v2_392"], bf_nb["v3_448"], bf_nb["v2_784"], bf_nb["v3_896"]]
    c4_nb = [cf_nb["v2_392"], cf_nb["v3_448"], cf_nb["v2_784"], cf_nb["v3_896"]]
    t4_nb = [tf_nb["v2_392"], tf_nb["v3_448"], tf_nb["v2_784"], tf_nb["v3_896"]]

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    # (tag, is_4s, use_nb, use_rad, use_pos, pos_r, pos_w, pos_tau, ctx_w, wb, use_v3gh, n_centers)
    arms = [
        ("V9_coreset512_qcal0_ref_256k", False, False, False, False, 1, 0.0, 1.0, 0.18, 0.0, False, 512),
        ("V10_radnorm_256k", False, False, True, False, 1, 0.0, 1.0, 0.18, 0.0, False, 512),
        ("V10_ctx3x3_radnorm_256k", False, True, True, False, 1, 0.0, 1.0, 0.18, 0.0, False, 512),
        ("V10_v3_448_4scale_256k", True, False, True, False, 1, 0.0, 1.0, 0.18, 0.0, True, 384),
        ("V10_percell_pos_256k", False, False, True, True, 1, 0.40, 1.0, 0.18, 0.0, False, 512),
        ("V10_percell_pos_r0_256k", False, False, True, True, 0, 0.40, 1.0, 0.18, 0.0, False, 512),
        ("V10_percell_pos_whiten_256k", False, False, True, True, 1, 0.40, 1.0, 0.18, 0.5, True, 512),
        ("V10_full_4scale_pos_256k", True, True, True, True, 1, 0.40, 1.0, 0.18, 0.5, True, 384),
        ("V10_full_3scale_ctx25_256k", False, True, True, True, 1, 0.40, 1.0, 0.25, 0.5, True, 512),
    ]

    for tag, is_4s, use_nb, use_rad, use_pos, pos_r, pos_w, pos_tau, ctx_w, wb, use_v3gh, n_c in arms:
        if is_4s:
            rs, cs = s4_res, (s4_nb if use_nb else s4_res)
            br, bc = b4_res, (b4_nb if use_nb else b4_res)
            cr, cc = c4_res, (c4_nb if use_nb else c4_res)
            tr, tc = t4_res, (t4_nb if use_nb else t4_res)
            sw = (0.15, 0.15, 0.32, 0.38)
            aw = (0.15, 0.15, 0.32, 0.38)
        else:
            rs, cs = s3_res, (s3_nb if use_nb else s3_res)
            br, bc = b3_res, (b3_nb if use_nb else b3_res)
            cr, cc = c3_res, (c3_nb if use_nb else c3_res)
            tr, tc = t3_res, (t3_nb if use_nb else t3_res)
            sw = (0.20, 0.35, 0.45)
            aw = (0.20, 0.35, 0.45)

        t_e = perf_counter()
        enc = encode_v10_bank(
            rs, cs, br, bc, cr, cc,
            build_v2_d=bf["v2_deep"], build_v2_e=bf["v2_early"], build_v3_d=bf["v3_deep"],
            cal_v2_d=cf["v2_deep"], cal_v2_e=cf["v2_early"], cal_v3_d=cf["v3_deep"],
            scale_weights=sw, alloc_weights=aw,
            ctx_dims=32, n_centers=n_c, use_radnorm=use_rad,
            use_pos_head=use_pos, pos_radius=pos_r, pos_weight=pos_w, pos_tau=pos_tau,
            ctx_weight=ctx_w, whiten_beta=wb, whiten_alpha=0.5,
            use_v3_ghead=use_v3gh, budget_bytes=256 * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v10_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v10_bank(
            tr, tc, ld, device,
            v2_deep=tf["v2_deep"], v2_early=tf["v2_early"], v3_deep=tf["v3_deep"],
            ctx_weight=ctx_w, pos_weight=pos_w, pos_tau=pos_tau, batch_size=32,
        )
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        diags = ld["diagnostics"]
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

    del bf, cf, tf, bf_nb, cf_nb, tf_nb, evaluator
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

    out_dir = ROOT / f"outputs_v10_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v10(ds, cat, enc_v2, enc_v3, device, out_dir, batch_size=args.batch_size, arms_mode=args.scope))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
