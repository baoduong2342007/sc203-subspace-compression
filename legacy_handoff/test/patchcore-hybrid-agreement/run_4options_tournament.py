"""Step 1: 4-Option Scientific Tournament on Development Datasets (VisA 12c + MVTec AD 15c, Seed 0).

Tests Options 1-3 and their synergy strictly on VisA + MVTec AD while keeping blind datasets
(KolektorSDD2, Magnetic Tile, BTAD) 100% untouched. Measures exact bank sizes, accuracy metrics,
and GPU FP16 forward latency on mvtec/bottle & visa/candle to objectively lock Multiscale-Subspace v2.
"""
from __future__ import annotations

import csv
import gc
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch
from torch.nn import functional as F

from predict import ROOT
from fast_inference import ordered_prefetch
from multiscale_subspace import (
    ARCH_SPECS,
    BLOCKS as V1_BLOCKS,
    SIZES,
    Detector,
    GlobalHead,
    Head,
    calibration as v1_calibration,
    fit_global_head as v1_fit_global_head,
    fit_head as v1_fit_head,
    global_descriptor as v1_global_descriptor,
    load_encoder,
    pack as v1_pack,
    prepare_encoder,
    quantize_columns,
    views,
)
from raw_scores import batches

SAVED_PATH = sys.path.copy()
BENCH_DIR = ROOT.parent / "sota-competitors-benchmark"
sys.path.append(str(BENCH_DIR))
from common import (
    CATEGORIES,
    VISA_CATEGORIES,
    load_mvtec_split,
    load_visa_split,
    save_json,
    start_device,
)
from metrics_ext import ExtendedLocalization, binary_auroc_and_ap
sys.path[:] = SAVED_PATH

ENCODERS = ROOT / "models/encoders-subspace"
OUT_DIR = ROOT / "outputs/v2-tournament"
EARLY_BLOCKS = (1, 3)
V2_BLOCKS = (5, 6, 7, 8)
ALL_EXTRACT_BLOCKS = (1, 3, 5, 6, 7, 8, 9)


def sample_paths(paths, limit, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(len(paths), min(limit, len(paths)), replace=False))
    return [paths[i] for i in ids]


def image_batches(paths, sizes=SIZES, preprocessing="full-frame", batch_size=4):
    def prepare(group):
        return [torch.stack(ims) for ims in zip(*(views(p, sizes, preprocessing) for p in group), strict=True)]
    yield from ordered_prefetch(batches(paths, batch_size), prepare, workers=4)


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 2.0) -> torch.Tensor:
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def extract_all_features(paths, encoder, device, preprocessing):
    """Single-pass extraction on GPU producing v1 (5,7,9) and v2 (5,6,7,8 + early 1,3) features."""
    idx_v1 = [ALL_EXTRACT_BLOCKS.index(b) for b in V1_BLOCKS]
    idx_v2 = [ALL_EXTRACT_BLOCKS.index(b) for b in V2_BLOCKS]
    idx_e = [ALL_EXTRACT_BLOCKS.index(b) for b in EARLY_BLOCKS]

    t392_v1, t392_v2 = [], []
    t784_v1, t784_v2 = [], []
    gd_v1, gd_v2_deep, gd_v2_early = [], [], []

    with torch.inference_mode():
        for batch in image_batches(paths, SIZES, preprocessing, batch_size=4):
            x0 = batch[0].to(device, dtype=torch.float16)
            lv0 = encoder.forward_intermediates(
                x0, indices=list(ALL_EXTRACT_BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            pts0 = [t[0].float() for t in lv0]
            tok0_v1 = sum(pts0[j] for j in idx_v1) / len(idx_v1)
            tok0_v2 = sum(pts0[j] for j in idx_v2) / len(idx_v2)
            pref0_v1 = sum(F.layer_norm(lv0[j][1].float(), (lv0[j][1].shape[-1],)).mean(1) for j in idx_v1) / len(idx_v1)
            pref0_v2 = sum(F.layer_norm(lv0[j][1].float(), (lv0[j][1].shape[-1],)).mean(1) for j in idx_v2) / len(idx_v2)

            early_tok = sum(pts0[j] for j in idx_e) / len(idx_e)
            g_early = torch.cat([
                F.normalize(early_tok.mean(1), dim=-1),
                F.normalize(early_tok.std(1), dim=-1),
            ], dim=-1)
            g_deep_v2 = torch.cat([
                F.normalize(pref0_v2, dim=-1),
                F.normalize(tok0_v2.mean(1), dim=-1),
            ], dim=-1)

            t392_v1.append(tok0_v1.half().cpu())
            t392_v2.append(tok0_v2.half().cpu())
            gd_v1.append(v1_global_descriptor(pref0_v1, tok0_v1).half().cpu())
            gd_v2_deep.append(g_deep_v2.half().cpu())
            gd_v2_early.append(g_early.half().cpu())

            x1 = batch[1].to(device, dtype=torch.float16)
            lv1 = encoder.forward_intermediates(
                x1, indices=list(V1_BLOCKS + (6, 8)), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True,
            )
            map_idx = {b: i for i, b in enumerate(V1_BLOCKS + (6, 8))}
            tok1_v1 = sum(lv1[map_idx[b]].float() for b in V1_BLOCKS) / len(V1_BLOCKS)
            tok1_v2 = sum(lv1[map_idx[b]].float() for b in V2_BLOCKS) / len(V2_BLOCKS)
            t784_v1.append(tok1_v1.half().cpu())
            t784_v2.append(tok1_v2.half().cpu())

    return {
        "t392_v1": torch.cat(t392_v1),
        "t784_v1": torch.cat(t784_v1),
        "gd_v1": torch.cat(gd_v1),
        "t392_v2": torch.cat(t392_v2),
        "t784_v2": torch.cat(t784_v2),
        "gd_v2_deep": torch.cat(gd_v2_deep),
        "gd_v2_early": torch.cat(gd_v2_early),
    }


def fit_head_v2(rows: torch.Tensor, *, tail_cap=256, context_dims=32, n_centers=320):
    """Exact/near-exact 1% residual basis (using complement QR if needed) + shared-scale context K-Means."""
    rows = rows.float()
    mu = rows.mean(0)
    x = rows - mu
    vals, vecs = torch.linalg.eigh((x.T @ x / len(x)).double())
    vals = vals.float().clamp_min(1e-8)
    vecs = vecs.float()
    cutoff = int(torch.searchsorted(vals.cumsum(0), 0.01 * vals.sum())) + 1
    d = rows.shape[1]
    k_keep = d - cutoff
    use_complement = (cutoff > tail_cap) and (k_keep <= tail_cap)
    if use_complement:
        main_basis = vecs[:, cutoff:]  # k_keep cols
        res_mode = 1  # complement
    else:
        ids = torch.linspace(0, cutoff - 1, min(tail_cap, cutoff), device=x.device).round().long()
        main_basis = vecs[:, ids]
        res_mode = 0  # direct tail

    # Reuse top context_dims from main_basis if complement, otherwise append scaled context_basis
    context_basis = vecs[:, -context_dims:] / vals[-context_dims:].pow(0.25)
    matrix, scales = quantize_columns(torch.cat([main_basis, context_basis], dim=1))
    approx_ctx = (
        torch.from_numpy(matrix[:, -context_dims:]).to(x.device).float()
        * torch.from_numpy(scales[-context_dims:]).to(x.device)
    )
    z = x @ approx_ctx
    rng = torch.Generator(device=x.device).manual_seed(0)
    centers = z[torch.randperm(len(z), generator=rng, device=x.device)[: min(n_centers, len(z))]].clone()
    for _ in range(10):
        sums = torch.zeros_like(centers)
        counts = centers.new_zeros((len(centers), 1))
        for block in z.split(4096):
            ids_k = torch.cdist(block, centers).argmin(1)
            weights = F.one_hot(ids_k, len(centers)).to(z.dtype)
            sums += weights.T @ block
            counts += weights.sum(0)[:, None]
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return dict(
        mu=mu.cpu().numpy().astype(np.float16),
        matrix=matrix,
        scales=scales,
        centers=centers.cpu().numpy().astype(np.float16),
        context_dims=np.int32(context_dims),
        res_mode=np.int32(res_mode),
    )


class FastHead:
    """Fast GEMM-based Head supporting both direct tail and QR-complement modes + FP16 TensorCore option."""
    def __init__(self, fields, device, use_fp16_gemm=True):
        self.device = device
        self.use_fp16_gemm = use_fp16_gemm
        self.mu = torch.as_tensor(fields["mu"], device=device).float()
        basis = torch.as_tensor(fields["matrix"], device=device).float() * torch.as_tensor(fields["scales"], device=device).float()
        self.c = int(fields["context_dims"]) if "context_dims" in fields else 48
        self.res_mode = int(fields["res_mode"]) if "res_mode" in fields else 0
        if self.res_mode == 1:
            q_orth, _ = torch.linalg.qr(basis[:, :-self.c])
            self.res_basis = q_orth
            self.basis = torch.cat([q_orth, basis[:, -self.c:]], dim=1)
        else:
            self.basis = basis
        self.basis_h = self.basis.half()
        self.mu_h = self.mu.half()
        self.centers = torch.as_tensor(fields["centers"], device=device).float()
        self.centers_h = self.centers.half()
        self.centers_sq = self.centers.square().sum(1)
        if "cal" in fields:
            self.cal = torch.as_tensor(fields["cal"], device=device).float()

    def components(self, tokens: torch.Tensor) -> torch.Tensor:
        n, patches, d = tokens.shape
        c = self.c
        if self.use_fp16_gemm:
            x_h = tokens.half() - self.mu_h
            proj = (x_h @ self.basis_h).float()
            if self.res_mode == 1:
                x_sq = x_h.float().square().sum(-1)
                r_sq = (x_sq - proj[..., :-c].square().sum(-1)).clamp_min(0)
                residual = (r_sq / max(1, d - (self.basis.shape[1] - c))).sqrt()
            else:
                residual = proj[..., :-c].square().mean(-1).sqrt()
            ctx = proj[..., -c:].reshape(-1, c)
            # Fast GEMM Euclidean distance: ||z||^2 + ||c||^2 - 2 z @ c^T
            ctx_sq = ctx.square().sum(1, keepdim=True)
            dists_sq = (ctx_sq + self.centers_sq[None, :] - 2.0 * (ctx @ self.centers.T)).clamp_min(0)
            nearest = dists_sq.amin(1).sqrt()
        else:
            x = tokens.float() - self.mu
            proj = x @ self.basis
            if self.res_mode == 1:
                r_sq = (x.square().sum(-1) - proj[..., :-c].square().sum(-1)).clamp_min(0)
                residual = (r_sq / max(1, d - (self.basis.shape[1] - c))).sqrt()
            else:
                residual = proj[..., :-c].square().mean(-1).sqrt()
            ctx = proj[..., -c:].reshape(-1, c)
            nearest = torch.cat([torch.cdist(b.contiguous(), self.centers).amin(1) for b in ctx.split(2048)])
        side = int(round(patches ** 0.5))
        return torch.stack([residual, nearest.reshape(n, patches)], 1).reshape(n, 2, side, side)

    def standardized(self, tokens: torch.Tensor) -> torch.Tensor:
        rows = self.components(tokens)
        center, spread = F.interpolate(self.cal, rows.shape[-2:], mode="bilinear", align_corners=False)
        return (rows - center) / spread


def adaptive_calibration(parts: torch.Tensor, mode: str = "snr_gate"):
    """Normal-only calibration supporting pooled, dynamic stationarity SNR gate, or shrinkage."""
    q = torch.quantile(parts, parts.new_tensor([0.50, 0.90]), dim=0)
    pooled = torch.quantile(parts.transpose(0, 1).flatten(1), parts.new_tensor([0.50, 0.90]), dim=1)
    location = F.adaptive_avg_pool2d(q, (14, 14))
    if mode == "pooled":
        alpha = 0.0
    elif mode == "alpha05":
        alpha = 0.05
    elif mode == "snr_gate":
        # Normal-only SNR: ratio of spatial median variation across 14x14 grid vs within-cell IQR
        between_std = location[0].flatten(1).std(dim=1)
        within_iqr = (location[1] - location[0]).flatten(1).mean(dim=1).clamp_min(1e-4)
        snr = float((between_std / within_iqr).mean())
        alpha = min(0.25, 0.16 * snr) if (len(parts) >= 50 and snr > 0.55) else 0.0
    else:
        alpha = 0.25
    levels = alpha * location + (1.0 - alpha) * pooled[:, :, None, None]
    cal = torch.stack([levels[0], (levels[1] - levels[0]).clamp_min(1e-4)]).cpu().numpy().astype(np.float16)
    return cal, alpha


def fit_subspace_residual_scorer(build_desc: torch.Tensor, k_keep: int = 16):
    d = build_desc.float()
    mu = d.mean(0)
    _, sv, vt = torch.linalg.svd(d - mu, full_matrices=False)
    k = min(k_keep, len(sv) - 1, d.shape[1] - 1)
    basis = vt[:k].T
    mat, sc = quantize_columns(basis)
    proj = torch.from_numpy(mat).to(d.device).float() * torch.from_numpy(sc).to(d.device).float()
    return mu, proj, mat, sc


def subspace_res(desc: torch.Tensor, mu: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    d = desc.float() - mu
    p = d @ proj
    return (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()


def multi_quantile_map_score(hm: torch.Tensor) -> torch.Tensor:
    flat = hm.flatten(1)
    n_pix = flat.shape[1]
    k02 = max(1, round(n_pix * 0.002))
    k10 = max(1, round(n_pix * 0.010))
    k30 = max(1, round(n_pix * 0.030))
    return (
        0.55 * flat.topk(k02, dim=1).values.mean(1)
        + 0.30 * flat.topk(k10, dim=1).values.mean(1)
        + 0.15 * flat.topk(k30, dim=1).values.mean(1)
    )


def pack_v2_size_check(fields_list, g_head_dict, category="test") -> int:
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(ZipInfo("recipe.json"), json.dumps({"method": "v2-test", "category": category}), compress_type=ZIP_DEFLATED)
        for side, fields in zip(SIZES, fields_list, strict=True):
            out = BytesIO()
            np.savez(out, **fields)
            zf.writestr(ZipInfo(f"{side}.npz"), out.getvalue(), compress_type=ZIP_DEFLATED)
        if g_head_dict is not None:
            g_out = BytesIO()
            np.savez(g_out, **g_head_dict)
            zf.writestr(ZipInfo("global-head.npz"), g_out.getvalue(), compress_type=ZIP_DEFLATED)
    return buf.tell()


def roi_zoom_eval(test_paths, preprocessing, encoder, blocks, h392: FastHead, h784: FastHead, device, *, use_blur=False):
    """Exact ViT crop forward pass on top K=2 suspicious 392x392 regions of 784x784 images."""
    # Pooled calibration for 784 crop invariance (scalar per channel)
    cal784_pool = h784.cal.mean(dim=(-2, -1), keepdim=True)  # (2, 2, 1, 1)
    win = torch.linspace(0.25, 1.0, 14, device=device)
    feather1d = torch.cat([win, win.flip(0)])  # (28,)
    feather2d = (feather1d[:, None] * feather1d[None, :])[None, None]  # (1, 1, 28, 28)

    hms = []
    with torch.inference_mode():
        for batch in image_batches(test_paths, SIZES, preprocessing, batch_size=4):
            x0, x1 = batch[0].to(device, dtype=torch.float16), batch[1].to(device, dtype=torch.float16)
            lv0 = encoder.forward_intermediates(x0, indices=list(blocks), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)
            tok0 = sum(t.float() for t in lv0) / len(lv0)
            p0 = h392.standardized(tok0)
            m0_28 = (0.82 * p0[:, :1] + 0.18 * p0[:, 1:])  # (B, 1, 28, 28)

            # Candidate grid 8x8 -> top-left in 28x28 coarse grid (stride 2 -> 0,2,4,...,14)
            # Score each 14x14 window using 0.7 * max + 0.3 * top4_mean
            B = x0.shape[0]
            wins = m0_28.unfold(2, 14, 2).unfold(3, 14, 2).reshape(B, 8, 8, -1)  # (B, 8, 8, 196)
            cand_sc = 0.7 * wins.max(dim=-1).values + 0.3 * wins.topk(4, dim=-1).values.mean(-1)  # (B, 8, 8)
            flat_sc = cand_sc.reshape(B, 64)
            idx1 = flat_sc.argmax(dim=1)
            r1, c1 = idx1 // 8, idx1 % 8

            # Suppress boxes within distance <= 3 in cand grid (overlap > ~40%)
            rr = torch.arange(8, device=device)[None, :]
            cc = torch.arange(8, device=device)[None, :]
            mask2 = ((rr - r1[:, None]).abs() <= 3)[:, :, None] & ((cc - c1[:, None]).abs() <= 3)[:, None, :]
            flat_sc2 = flat_sc.masked_fill(mask2.reshape(B, 64), -1e9)
            idx2 = flat_sc2.argmax(dim=1)
            r2, c2 = idx2 // 8, idx2 % 8

            # Gather 2 crops of 392x392 per image -> 2*B images
            crops = []
            boxes = []
            for bi in range(B):
                for ry, cx in ((int(r1[bi]), int(c1[bi])), (int(r2[bi]), int(c2[bi]))):
                    y_px, x_px = ry * 2 * 14, cx * 2 * 14  # stride-2 in 28x28 == 28px step in 784
                    crops.append(x1[bi : bi + 1, :, y_px : y_px + 392, x_px : x_px + 392])
                    boxes.append((bi, ry * 4, cx * 4))  # top-left in 56x56 grid! (ry*2 coarse == ry*4 fine)
            crops_t = torch.cat(crops, dim=0)
            lv_c = encoder.forward_intermediates(crops_t, indices=list(blocks), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)
            tok_c = sum(t.float() for t in lv_c) / len(lv_c)
            parts_c = h784.components(tok_c)  # (2B, 2, 28, 28)
            std_c = (parts_c - cal784_pool[0]) / cal784_pool[1]
            mc_28 = 0.82 * std_c[:, :1] + 0.18 * std_c[:, 1:]

            # Feather-blend zoomed fine maps onto 56x56 coarse baseline canvas
            m0_56 = F.interpolate(m0_28, (56, 56), mode="bilinear", align_corners=False)
            num = torch.zeros_like(m0_56)
            den = torch.zeros_like(m0_56)
            for k_idx, (bi, y56, x56) in enumerate(boxes):
                num[bi : bi + 1, :, y56 : y56 + 28, x56 : x56 + 28] += feather2d * mc_28[k_idx : k_idx + 1]
                den[bi : bi + 1, :, y56 : y56 + 28, x56 : x56 + 28] += feather2d
            fine_56 = torch.where(den > 0, num / den.clamp_min(1e-6), m0_56)
            hm_56 = 0.4 * m0_56 + 0.6 * fine_56
            hm_224 = F.interpolate(hm_56, (224, 224), mode="bilinear", align_corners=False)[:, 0]
            if use_blur:
                hm_224 = 0.65 * hm_224 + 0.35 * gaussian_blur_separable(hm_224, k_size=3, sigma=2.0)
            hms.append(hm_224.cpu())
    return torch.cat(hms)


def score_variant(name, labels, evaluator, device, sc_t, hm_t, bank_bytes=0):
    res = evaluator.evaluate_device(hm_t.to(device=device, dtype=torch.float32))
    ia, ip = binary_auroc_and_ap(labels, sc_t.detach().cpu().numpy())
    return dict(
        variant=name,
        bank_kib=bank_bytes / 1024.0,
        image_auroc=float(ia),
        image_ap=float(ip),
        **{k: float(v) if isinstance(v, (int, float)) else v for k, v in res.items()},
    )


def eval_map_pair(t_toks, heads, device, *, use_blur=False):
    ms = []
    for i, tt in enumerate(t_toks):
        p_all = torch.cat([heads[i].standardized(tt[s : s + 8].to(device)) for s in range(0, len(tt), 8)])
        ms.append(0.82 * p_all[:, :1] + 0.18 * p_all[:, 1:])
    m224 = [F.interpolate(m, (224, 224), mode="bilinear", align_corners=False)[:, 0] for m in ms]
    hm = 0.4 * m224[0] + 0.6 * m224[1]
    if use_blur:
        hm = 0.65 * hm + 0.35 * gaussian_blur_separable(hm, k_size=3, sigma=2.0)
    return hm


def fit_head_and_eval_variant(
    b_toks, c_toks, t_toks, device, *,
    tail_cap=224, context_dims=48, n_centers=320,
    cal_mode="v1", use_fp16_gemm=True, use_blur=False,
):
    rng = np.random.default_rng(0)
    n_tok_per_img = 384 if len(b_toks[0]) <= 128 else 256
    pools = [[] for _ in b_toks]
    for start in range(0, len(b_toks[0]), 2):
        for i, bt in enumerate(b_toks):
            for row in bt[start : start + 2]:
                pools[i].append(row[rng.choice(len(row), n_tok_per_img, replace=False)])
    pools = [torch.cat(p).to(device) for p in pools]
    fields = [fit_head_v2(p, tail_cap=tail_cap, context_dims=context_dims, n_centers=n_centers) for p in pools]
    heads = [FastHead(f, device, use_fp16_gemm=use_fp16_gemm) for f in fields]
    alphas = []
    for i, ct in enumerate(c_toks):
        parts = torch.cat([heads[i].components(ct[s : s + 8].to(device)) for s in range(0, len(ct), 8)])
        if cal_mode == "v1":
            fields[i]["cal"] = v1_calibration(parts)
            alphas.append(0.25)
        else:
            cal_arr, a = adaptive_calibration(parts, mode=cal_mode)
            fields[i]["cal"] = cal_arr
            alphas.append(a)
    heads = [FastHead(f, device, use_fp16_gemm=use_fp16_gemm) for f in fields]
    hm_c = eval_map_pair(c_toks, heads, device, use_blur=use_blur)
    hm_t = eval_map_pair(t_toks, heads, device, use_blur=use_blur)
    return fields, heads, hm_c, hm_t, float(np.mean(alphas))


def compute_pa2_global_score(
    b_deep, c_deep, t_deep,
    b_early, c_early, t_early,
    hm_c, hm_t, device,
    *, use_hinge=True, k_deep=16, k_early=12,
):
    mu_d, proj_d, mat_d, sc_d = fit_subspace_residual_scorer(b_deep.to(device), k_keep=k_deep)
    mu_e, proj_e, mat_e, sc_e = fit_subspace_residual_scorer(b_early.to(device), k_keep=k_early)

    cd_res = subspace_res(c_deep.to(device), mu_d, proj_d)
    td_res = subspace_res(t_deep.to(device), mu_d, proj_d)
    ce_res = subspace_res(c_early.to(device), mu_e, proj_e)
    te_res = subspace_res(t_early.to(device), mu_e, proj_e)

    cm_sc = multi_quantile_map_score(hm_c)
    tm_sc = multi_quantile_map_score(hm_t)

    m50, m90 = torch.quantile(cm_sc, cm_sc.new_tensor([0.50, 0.90]))
    d50, d90 = torch.quantile(cd_res, cd_res.new_tensor([0.50, 0.90]))
    e50, e90 = torch.quantile(ce_res, ce_res.new_tensor([0.50, 0.90]))

    zm = (tm_sc - m50) / (m90 - m50).clamp_min(1e-3)
    zd = (td_res - d50) / (d90 - d50).clamp_min(1e-4)
    ze = (te_res - e50) / (e90 - e50).clamp_min(1e-4)

    g_pack = dict(
        mu_d=mu_d.cpu().numpy().astype(np.float16), mat_d=mat_d, sc_d=sc_d,
        mu_e=mu_e.cpu().numpy().astype(np.float16), mat_e=mat_e, sc_e=sc_e,
        stats=np.array([float(m50), float((m90 - m50).clamp_min(1e-3)),
                        float(d50), float((d90 - d50).clamp_min(1e-4)),
                        float(e50), float((e90 - e50).clamp_min(1e-4))], dtype=np.float32),
    )
    if use_hinge:
        sc_t = zm + 0.20 * F.softplus(zd - 0.5) + 0.16 * F.softplus(ze - 0.5)
    else:
        sc_t = zm + 0.10 * zd + 0.08 * ze
    return sc_t, g_pack


def benchmark_gpu_latency(encoder, device, preprocessing, path_sample):
    """Profile pure GPU forward latency (ms) on mvtec/bottle and visa/candle for v1, v2_full, v2_zoom."""
    vs = views(path_sample, SIZES, preprocessing)
    x0 = vs[0][None].to(device, dtype=torch.float16)
    x1 = vs[1][None].to(device, dtype=torch.float16)
    crops = torch.cat([x1[:, :, :392, :392], x1[:, :, 196:588, 196:588]], dim=0)

    # Dummy heads matching exact dimensions
    f_v1 = fit_head_v2(torch.randn((8192, 768), device=device), tail_cap=224, context_dims=48, n_centers=320)
    f_v1["cal"] = np.ones((2, 2, 14, 14), dtype=np.float16)
    h0_v1, h1_v1 = FastHead(f_v1, device, use_fp16_gemm=False), FastHead(f_v1, device, use_fp16_gemm=False)

    f_v2 = fit_head_v2(torch.randn((8192, 768), device=device), tail_cap=256, context_dims=32, n_centers=320)
    f_v2["cal"] = np.ones((2, 2, 14, 14), dtype=np.float16)
    h0_v2, h1_v2 = FastHead(f_v2, device, use_fp16_gemm=True), FastHead(f_v2, device, use_fp16_gemm=True)

    # Cut 9-block copy in memory for exact timing of 9-block encoder!
    import copy
    enc9 = copy.deepcopy(encoder)
    enc9.blocks = enc9.blocks[:9]
    enc9.eval()

    def time_fn(fn, steps=60):
        for _ in range(15):
            fn()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        ts = []
        for _ in range(steps):
            t0 = perf_counter()
            fn()
            torch.cuda.synchronize(device)
            ts.append(1000.0 * (perf_counter() - t0))
        return float(np.median(ts)), float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

    def step_v1():
        lv0 = encoder.forward_intermediates(x0, indices=list(V1_BLOCKS), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True)
        t0 = sum(t[0].float() for t in lv0) / 3
        lv1 = encoder.forward_intermediates(x1, indices=list(V1_BLOCKS), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)
        t1 = sum(t.float() for t in lv1) / 3
        m0 = h0_v1.standardized(t0)
        m1 = h1_v1.standardized(t1)
        _ = 0.4 * F.interpolate(0.82 * m0[:, :1] + 0.18 * m0[:, 1:], (224, 224), mode="bilinear", align_corners=False) + \
            0.6 * F.interpolate(0.82 * m1[:, :1] + 0.18 * m1[:, 1:], (224, 224), mode="bilinear", align_corners=False)

    def step_v2_full():
        lv0 = enc9.forward_intermediates(x0, indices=list(ALL_EXTRACT_BLOCKS[:-1]), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True)
        t0 = (lv0[2][0].float() + lv0[3][0].float() + lv0[4][0].float() + lv0[5][0].float()) * 0.25
        lv1 = enc9.forward_intermediates(x1, indices=list(V2_BLOCKS), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)
        t1 = (lv1[0].float() + lv1[1].float() + lv1[2].float() + lv1[3].float()) * 0.25
        m0 = h0_v2.standardized(t0)
        m1 = h1_v2.standardized(t1)
        hm = 0.4 * F.interpolate(0.82 * m0[:, :1] + 0.18 * m0[:, 1:], (224, 224), mode="bilinear", align_corners=False) + \
             0.6 * F.interpolate(0.82 * m1[:, :1] + 0.18 * m1[:, 1:], (224, 224), mode="bilinear", align_corners=False)
        _ = 0.65 * hm + 0.35 * gaussian_blur_separable(hm, 3, 2.0)

    def step_v2_zoom():
        lv0 = enc9.forward_intermediates(x0, indices=list(ALL_EXTRACT_BLOCKS[:-1]), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True)
        t0 = (lv0[2][0].float() + lv0[3][0].float() + lv0[4][0].float() + lv0[5][0].float()) * 0.25
        m0 = h0_v2.standardized(t0)
        m0_28 = 0.82 * m0[:, :1] + 0.18 * m0[:, 1:]
        wins = m0_28.unfold(2, 14, 2).unfold(3, 14, 2).reshape(1, 64, 196)
        _ = wins.topk(4, dim=-1).values.mean(-1).topk(2, dim=1)
        lv_c = enc9.forward_intermediates(crops, indices=list(V2_BLOCKS), norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)
        t_c = (lv_c[0].float() + lv_c[1].float() + lv_c[2].float() + lv_c[3].float()) * 0.25
        _ = h1_v2.standardized(t_c)

    p50_v1, vram_v1 = time_fn(step_v1)
    p50_v2f, vram_v2f = time_fn(step_v2_full)
    p50_v2z, vram_v2z = time_fn(step_v2_zoom)
    del enc9
    torch.cuda.empty_cache()
    return {
        "v1_ms": p50_v1, "v1_vram_mib": vram_v1,
        "v2_full_ms": p50_v2f, "v2_full_vram_mib": vram_v2f,
        "v2_zoom_ms": p50_v2z, "v2_zoom_vram_mib": vram_v2z,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = start_device()
    b14_path = prepare_encoder(ENCODERS, arch="b14")
    b14_digest = hashlib.sha256(b14_path.read_bytes()).hexdigest()
    encoder = load_encoder(b14_path, device, b14_digest, arch="b14")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Latency benchmark on representative bottle & candle
    sample_bottle = load_mvtec_split("bottle")["splits"]["test"]["paths"][0]
    sample_candle = load_visa_split("candle")["splits"]["test"]["paths"][0]
    lat_bottle = benchmark_gpu_latency(encoder, device, "center-crop", sample_bottle)
    lat_candle = benchmark_gpu_latency(encoder, device, "full-frame", sample_candle)
    save_json(OUT_DIR / "latency_bench.json", {"bottle": lat_bottle, "candle": lat_candle})
    print("GPU Latency (pure fwd FP16): bottle=", lat_bottle, "candle=", lat_candle, flush=True)

    rows = []
    t_start = perf_counter()
    for ds in ("visa", "mvtec"):
        cats = VISA_CATEGORIES if ds == "visa" else CATEGORIES
        pp = "center-crop" if ds == "mvtec" else "full-frame"
        for cat in cats:
            cp = cache_dir / f"{ds}__{cat}.json"
            if cp.exists():
                rows.extend(json.loads(cp.read_text(encoding="utf-8")))
                continue
            print(f"[Tournament] {ds}/{cat}", flush=True)
            data = load_visa_split(cat) if ds == "visa" else load_mvtec_split(cat)
            ev = ExtendedLocalization(data["masks"]).on_device(device)
            labels = data["labels"]

            # Fixed Bug 1 (nested random permutation so b_128 is strictly a 128-image subset of b_256)
            build_all = data["splits"]["build"]["paths"]
            perm = np.random.default_rng(0).permutation(len(build_all))
            idx_256 = np.sort(perm[: min(256, len(build_all))])
            idx_128_set = set(perm[: min(128, len(build_all))].tolist())
            b_256 = [build_all[i] for i in idx_256]
            sel_128 = torch.as_tensor([pos for pos, orig_i in enumerate(idx_256) if orig_i in idx_128_set], dtype=torch.long)
            c_64 = sample_paths(data["splits"]["calibration"]["paths"], 64, 0)
            t_all = data["splits"]["test"]["paths"]

            bf = extract_all_features(b_256, encoder, device, pp)
            cf = extract_all_features(c_64, encoder, device, pp)
            tf = extract_all_features(t_all, encoder, device, pp)

            bf_128 = {k: v.index_select(0, sel_128) for k, v in bf.items()}
            cat_rows = []

            # 0. v1 locked exact reproduction
            f0, h0, hm0_c, hm0_t, _ = fit_head_and_eval_variant(
                [bf_128["t392_v1"], bf_128["t784_v1"]], [cf["t392_v1"], cf["t784_v1"]], [tf["t392_v1"], tf["t784_v1"]],
                device, tail_cap=224, context_dims=48, n_centers=320, cal_mode="v1", use_fp16_gemm=False, use_blur=False,
            )
            gh0 = v1_fit_global_head(bf_128["gd_v1"].to(device), cf["gd_v1"].to(device), hm0_c.flatten(1).topk(100, dim=1).values.mean(1))
            sc0 = GlobalHead(gh0, device).fuse(hm0_t.flatten(1).topk(100, dim=1).values.mean(1), tf["gd_v1"].to(device))
            b0 = pack_v2_size_check(f0, gh0, cat)
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("0_v1_locked", labels, ev, device, sc0, hm0_t, b0)))

            # 1. PA1a: 9-block (5,6,7,8) ONLY (128 imgs, v1 cal)
            f1, h1, hm1_c, hm1_t, _ = fit_head_and_eval_variant(
                [bf_128["t392_v2"], bf_128["t784_v2"]], [cf["t392_v2"], cf["t784_v2"]], [tf["t392_v2"], tf["t784_v2"]],
                device, tail_cap=224, context_dims=48, n_centers=320, cal_mode="v1", use_fp16_gemm=True, use_blur=False,
            )
            gh1 = v1_fit_global_head(bf_128["gd_v2_deep"].to(device), cf["gd_v2_deep"].to(device), hm1_c.flatten(1).topk(100, dim=1).values.mean(1))
            sc1 = GlobalHead(gh1, device).fuse(hm1_t.flatten(1).topk(100, dim=1).values.mean(1), tf["gd_v2_deep"].to(device))
            b1 = pack_v2_size_check(f1, gh1, cat)
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("1_PA1a_blocks5678", labels, ev, device, sc1, hm1_t, b1)))

            # 2. PA1: blocks5678 + 256 build + full tail_cap=256/ctx=32 + SNR stationarity gate + light multi-receptive blur
            f2, h2, hm2_c, hm2_t, alpha_snr = fit_head_and_eval_variant(
                [bf["t392_v2"], bf["t784_v2"]], [cf["t392_v2"], cf["t784_v2"]], [tf["t392_v2"], tf["t784_v2"]],
                device, tail_cap=256, context_dims=32, n_centers=320, cal_mode="snr_gate", use_fp16_gemm=True, use_blur=True,
            )
            gh2 = v1_fit_global_head(bf["gd_v2_deep"].to(device), cf["gd_v2_deep"].to(device), hm2_c.flatten(1).topk(100, dim=1).values.mean(1))
            sc2 = GlobalHead(gh2, device).fuse(hm2_t.flatten(1).topk(100, dim=1).values.mean(1), tf["gd_v2_deep"].to(device))
            b2 = pack_v2_size_check(f2, gh2, cat)
            cat_rows.append(dict(dataset=ds, category=cat, alpha_snr=alpha_snr, **score_variant("2_PA1_full_loc_snr", labels, ev, device, sc2, hm2_t, b2)))

            # 2b. Same PA1 with fixed shrinkage alpha=0.05 (to verify whether dynamic SNR gate beats fixed shrinkage)
            f2b, _, hm2b_c, hm2b_t, _ = fit_head_and_eval_variant(
                [bf["t392_v2"], bf["t784_v2"]], [cf["t392_v2"], cf["t784_v2"]], [tf["t392_v2"], tf["t784_v2"]],
                device, tail_cap=256, context_dims=32, n_centers=320, cal_mode="alpha05", use_fp16_gemm=True, use_blur=True,
            )
            sc2b = GlobalHead(gh2, device).fuse(hm2b_t.flatten(1).topk(100, dim=1).values.mean(1), tf["gd_v2_deep"].to(device))
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("2b_PA1_alpha05", labels, ev, device, sc2b, hm2b_t, b2)))

            # 3. PA2 ONLY (on 0_v1_locked maps): Early (1,3) + Deep Global Subspace + Multi-Quantile + Hinge
            sc3, gpack3 = compute_pa2_global_score(
                bf_128["gd_v1"], cf["gd_v1"], tf["gd_v1"],
                bf_128["gd_v2_early"], cf["gd_v2_early"], tf["gd_v2_early"],
                hm0_c, hm0_t, device, use_hinge=True,
            )
            b3 = pack_v2_size_check(f0, gpack3, cat)
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("3_PA2_early_deep_hinge", labels, ev, device, sc3, hm0_t, b3)))

            # 3b. PA2 linear global (no hinge) on v1 maps for reference
            sc3_lin, _ = compute_pa2_global_score(
                bf_128["gd_v1"], cf["gd_v1"], tf["gd_v1"],
                bf_128["gd_v2_early"], cf["gd_v2_early"], tf["gd_v2_early"],
                hm0_c, hm0_t, device, use_hinge=False,
            )
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("3b_PA2_early_deep_linear", labels, ev, device, sc3_lin, hm0_t, b3)))

            # 4. PA3b ROI-Zoom K=2 on 9-block (5,6,7,8) with GEMM
            hm_z_v1 = roi_zoom_eval(t_all, pp, encoder, V2_BLOCKS, h1[0], h1[1], device, use_blur=False)
            sc_z_v1 = hm_z_v1.flatten(1).topk(100, dim=1).values.mean(1)
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("4_PA3_roi_zoom_9blk", labels, ev, device, sc_z_v1, hm_z_v1, b1)))

            # 5. SYNERGY FULL (PA1 + PA2_hinge + PA3_gemm_9blk)
            sc6, gpack6 = compute_pa2_global_score(
                bf["gd_v2_deep"], cf["gd_v2_deep"], tf["gd_v2_deep"],
                bf["gd_v2_early"], cf["gd_v2_early"], tf["gd_v2_early"],
                hm2_c, hm2_t, device, use_hinge=True,
            )
            b6 = pack_v2_size_check(f2, gpack6, cat)
            cat_rows.append(dict(dataset=ds, category=cat, alpha_snr=alpha_snr, **score_variant("5_SYNERGY_full", labels, ev, device, sc6, hm2_t, b6)))

            # 6. SYNERGY ZOOM (PA1 + PA2_hinge + PA3_roi_zoom_k2) — same bank as 5_SYNERGY_full!
            hm_z_v2 = roi_zoom_eval(t_all, pp, encoder, V2_BLOCKS, h2[0], h2[1], device, use_blur=True)
            # Re-standardize using h2/gpack6 cal stats computed identically on hm_z_v2
            zm_z = (multi_quantile_map_score(hm_z_v2.to(device)) - gpack6["stats"][0]) / gpack6["stats"][1]
            mu_d = torch.as_tensor(gpack6["mu_d"], device=device).float()
            pr_d = torch.as_tensor(gpack6["mat_d"], device=device).float() * torch.as_tensor(gpack6["sc_d"], device=device).float()
            mu_e = torch.as_tensor(gpack6["mu_e"], device=device).float()
            pr_e = torch.as_tensor(gpack6["mat_e"], device=device).float() * torch.as_tensor(gpack6["sc_e"], device=device).float()
            zd_z = (subspace_res(tf["gd_v2_deep"].to(device), mu_d, pr_d) - gpack6["stats"][2]) / gpack6["stats"][3]
            ze_z = (subspace_res(tf["gd_v2_early"].to(device), mu_e, pr_e) - gpack6["stats"][4]) / gpack6["stats"][5]
            sc7 = zm_z + 0.20 * F.softplus(zd_z - 0.5) + 0.16 * F.softplus(ze_z - 0.5)
            cat_rows.append(dict(dataset=ds, category=cat, **score_variant("6_SYNERGY_zoom", labels, ev, device, sc7, hm_z_v2, b6)))

            save_json(cp, cat_rows)
            rows.extend(cat_rows)
            del bf, cf, tf, bf_128, ev
            torch.cuda.empty_cache()
            gc.collect()

    # Write per-category and macro summary CSVs
    per_cat_p = OUT_DIR / "tournament_per_category.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with per_cat_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    variants = list(dict.fromkeys(r["variant"] for r in rows))
    summary = []
    for ds in ("visa", "mvtec"):
        for var in variants:
            sub = [r for r in rows if r["dataset"] == ds and r["variant"] == var]
            screw = next((r for r in sub if r["category"] == "screw"), None)
            pcb4 = next((r for r in sub if r["category"] == "pcb4"), None)
            summary.append(dict(
                dataset=ds,
                variant=var,
                n_cats=len(sub),
                bank_max_kib=max(r["bank_kib"] for r in sub),
                bank_mean_kib=float(np.mean([r["bank_kib"] for r in sub])),
                small_aupro_05_pct=100 * float(np.mean([r["small_aupro_05"] for r in sub])),
                aupro_05_pct=100 * float(np.mean([r["aupro_05"] for r in sub])),
                aupro_30_pct=100 * float(np.mean([r["aupro_30"] for r in sub])),
                pixel_ap_pct=100 * float(np.mean([r["pixel_ap"] for r in sub])),
                image_auroc_pct=100 * float(np.mean([r["image_auroc"] for r in sub])),
                image_ap_pct=100 * float(np.mean([r["image_ap"] for r in sub])),
                key_cat_sp5_pct=100 * (pcb4["small_aupro_05"] if pcb4 else screw["small_aupro_05"]),
                key_cat_iauroc_pct=100 * (pcb4["image_auroc"] if pcb4 else screw["image_auroc"]),
            ))

    sum_p = OUT_DIR / "tournament_summary.csv"
    skeys = list(summary[0].keys())
    with sum_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=skeys)
        w.writeheader()
        w.writerows(summary)

    # Compute Balanced Dominance Score across VisA + MVTec
    v1_rows = {r["dataset"]: r for r in summary if r["variant"] == "0_v1_locked"}
    t_v1 = 0.5 * (lat_bottle["v1_ms"] + lat_candle["v1_ms"])
    t_v2f = 0.5 * (lat_bottle["v2_full_ms"] + lat_candle["v2_full_ms"])
    t_v2z = 0.5 * (lat_bottle["v2_zoom_ms"] + lat_candle["v2_zoom_ms"])
    scores_board = []
    for var in variants:
        r_vi = next(r for r in summary if r["dataset"] == "visa" and r["variant"] == var)
        r_mv = next(r for r in summary if r["dataset"] == "mvtec" and r["variant"] == var)
        d_sp5 = 0.5 * ((r_vi["small_aupro_05_pct"] - v1_rows["visa"]["small_aupro_05_pct"]) + (r_mv["small_aupro_05_pct"] - v1_rows["mvtec"]["small_aupro_05_pct"]))
        d_ia = 0.5 * ((r_vi["image_auroc_pct"] - v1_rows["visa"]["image_auroc_pct"]) + (r_mv["image_auroc_pct"] - v1_rows["mvtec"]["image_auroc_pct"]))
        d_px = 0.5 * ((r_vi["pixel_ap_pct"] - v1_rows["visa"]["pixel_ap_pct"]) + (r_mv["pixel_ap_pct"] - v1_rows["mvtec"]["pixel_ap_pct"]))
        d_p30 = 0.5 * ((r_vi["aupro_30_pct"] - v1_rows["visa"]["aupro_30_pct"]) + (r_mv["aupro_30_pct"] - v1_rows["mvtec"]["aupro_30_pct"]))
        t_cand = t_v2z if "zoom" in var else (t_v1 if var.startswith("0_") or var.startswith("3") else t_v2f)
        dom = d_sp5 + 0.8 * d_ia + 0.5 * d_px + 0.5 * d_p30 + 2.0 * (t_v1 - t_cand) / t_v1
        scores_board.append(dict(
            variant=var,
            dominance_score=dom,
            d_sp5=d_sp5, d_ia=d_ia, d_px=d_px, d_p30=d_p30,
            fwd_ms_avg=t_cand,
            max_bank_kib=max(r_vi["bank_max_kib"], r_mv["bank_max_kib"]),
            screw_iauroc=r_mv["key_cat_iauroc_pct"],
            pcb4_sp5=r_vi["key_cat_sp5_pct"],
        ))
    save_json(OUT_DIR / "winner_selection.json", {"latencies": {"bottle": lat_bottle, "candle": lat_candle}, "board": scores_board})
    print(f"\nCompleted tournament in {perf_counter() - t_start:.1f}s")
    for row in scores_board:
        print(f"  {row['variant']:26s} | dom={row['dominance_score']:+6.2f} | dSP5={row['d_sp5']:+5.2f} | dIA={row['d_ia']:+5.2f} | dPx={row['d_px']:+5.2f} | dP30={row['d_p30']:+5.2f} | ms={row['fwd_ms_avg']:5.1f} | maxKiB={row['max_bank_kib']:5.1f} | screwI={row['screw_iauroc']:5.2f} | pcb4SP5={row['pcb4_sp5']:5.2f}")


if __name__ == "__main__":
    main()
