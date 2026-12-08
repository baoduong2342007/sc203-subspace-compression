"""V11 Breakthrough Runner (Iteration 4):
- Surgical fixes for V10 VisA bottlenecks:
  1. Coarse-only PatchCore 3x3 Context (only on v2_392, keeping 56x56 v2_784 & v3_896 razor-sharp!)
  2. Scale-adaptive ctx_weight=(0.28, 0.16, 0.16)
  3. Per-cell MAX-CAL (max_cal(y,x)) hinged Positional Head (eliminates 5% normal tail FP on pcb2/3/chewinggum!)
  4. Leaner GlobalHeadV3 (k=8/6/8 -> saves +6 KiB for extra U_minor columns)
- New Innovations:
  5. Dual-Backbone Positional Prototype Head (v2_392 + v3_448 joint 14x14)
  6. Fine-Scale Max-Agreement Fusion (+0.15 * max(z_v2_784, z_v3_896))
  7. Smooth Top-2 Soft-Min Coreset k-NN (0.65*d1 + 0.35*d2)
  8. Tri-Hybrid ViT (DINOv2 + DINOv3) + CNN (WideResNet50 layer1+layer2 @ 448, 56x56, 768-D, zero patch-grid aliasing!)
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
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
import torchvision.models as tvm

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from sc203_bplus.features import build_transform
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
    fit_pca_spectrum,
    load_class_bank,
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
    _compute_whiten_weights,
)
from run_v8_unified import multi_quantile_map_score
from run_v9_breakthrough import (
    _score_pos_grid,
    fit_pooled_qcal,
    unpack_dequant_int4_rows,
)
from run_v10_breakthrough import (
    fit_global_head_v3_int4,
    fit_radnorm_coreset_context,
    smooth_tokens_3x3,
)

from exp_paths import ENC_WRN50_PATH, locked_manifest

ROOT = Path(__file__).resolve().parent


class WRN50Layer12(torch.nn.Module):
    def __init__(self, safetensors_path: Path) -> None:
        super().__init__()
        base = tvm.wide_resnet50_2(weights=None)
        sd = load_file(str(safetensors_path))
        base.load_state_dict(sd, strict=False)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        l1 = self.layer1(x)
        l2 = self.layer2(l1)
        l1_p = F.avg_pool2d(l1.float(), kernel_size=2, stride=2)
        l2_f = l2.float()
        # Balance layer1 (256-ch) & layer2 (512-ch) before concatenating to 768-D L2-normalized tokens
        cat = torch.cat([F.normalize(l1_p, dim=1), F.normalize(l2_f, dim=1)], dim=1)  # (B, 768, 56, 56)
        tok = cat.flatten(2).transpose(1, 2)  # (B, 3136, 768)
        return F.normalize(tok, dim=-1)


def load_offline_wrn50_l12(safetensors_path: Path, device: torch.device) -> WRN50Layer12:
    return WRN50Layer12(safetensors_path).eval().requires_grad_(False).half().to(device)


@torch.no_grad()
def extract_v11_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    enc_cnn: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract L2-norm (v2_392, v3_448, v2_784, v3_896, cnn_448) + Dual Global Descriptors (v2_deep, v2_early, v3_deep)."""
    tf392 = build_transform(392, preprocessing)
    tf448 = build_transform(448, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf448(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v3_448, out_v2_784, out_v3_896, out_cnn = [], [], [], [], []
    out_v2_deep, out_v2_early, out_v3_deep = [], [], []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            items = list(pool.map(_load, chunk))

            b392 = torch.stack([x[0] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_0 = enc_v2.forward_intermediates(
                b392, indices=[1, 3, 5, 6, 7, 8, 9], norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            e_tok = 0.5 * (lv2_0[0][0].float() + lv2_0[1][0].float())
            d_tok = sum(t[0].float() for t in lv2_0[2:]) / 5.0
            d_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in lv2_0[2:]) / 5.0
            out_v2_deep.append(torch.cat([F.normalize(d_pref, dim=-1), F.normalize(d_tok.mean(1), dim=-1)], dim=-1).half().cpu())
            out_v2_early.append(torch.cat([F.normalize(e_tok.mean(1), dim=-1), F.normalize(e_tok.std(1), dim=-1)], dim=-1).half().cpu())
            out_v2_392.append(F.normalize(d_tok, dim=-1).half().cpu())
            del b392, lv2_0, e_tok, d_tok, d_pref

            b448 = torch.stack([x[1] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            out_cnn.append(enc_cnn(b448).half().cpu())
            lv3_0 = enc_v3.forward_intermediates(
                b448, indices=[5, 6, 7, 8, 9, 11], norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            v3_tok = sum(t[0].float() for t in lv3_0[:5]) / 5.0
            v3_sem = (lv3_0[3][0].float() + lv3_0[4][0].float() + lv3_0[5][0].float()) / 3.0
            v3_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in lv3_0[3:]) / 5.0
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
        "cnn_448": torch.cat(out_cnn, dim=0),
        "v2_deep": torch.cat(out_v2_deep, dim=0),
        "v2_early": torch.cat(out_v2_early, dim=0),
        "v3_deep": torch.cat(out_v3_deep, dim=0),
    }


@torch.no_grad()
def fit_maxcal_pos_head(
    sp_a: PCASpectrum,
    build_a: torch.Tensor,
    cal_a: torch.Tensor,
    *,
    sp_b: PCASpectrum | None = None,
    build_b: torch.Tensor | None = None,
    cal_b: torch.Tensor | None = None,
    pos_dims: int = 16,
    grid_size: int = 14,
    window_radius: int = 1,
    min_cal_samples: int = 24,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Fit 14x14 shift-tolerant Positional Head with per-cell MAX-CAL (max_cal(y,x)) hinge baseline.

    Supports single-backbone (v2_392, 16-D) or dual-backbone (v2_392 12-D + v3_448 12-D = 24-D).
    """
    is_dual = sp_b is not None and build_b is not None and cal_b is not None
    c_each = 12 if is_dual else pos_dims
    dim = sp_a.dim
    c_d = dct2_matrix(dim, dtype=torch.float32)
    c_d_gpu = dct2_matrix(dim, device=device, dtype=torch.float32)

    pk_a, sc_a = quantize_pack_int4_columns(c_d @ sp_a.evecs[:, :c_each].float())
    proj_a = c_d_gpu.T @ unpack_dequant_int4_columns(pk_a, sc_a, dim, device)
    mu_a = sp_a.mu.to(device=device, dtype=torch.float32)

    if is_dual:
        assert sp_b is not None
        pk_b, sc_b = quantize_pack_int4_columns(c_d @ sp_b.evecs[:, :c_each].float())
        proj_b = c_d_gpu.T @ unpack_dequant_int4_columns(pk_b, sc_b, dim, device)
        mu_b = sp_b.mu.to(device=device, dtype=torch.float32)
    else:
        pk_b = sc_b = proj_b = mu_b = None

    def _grid_feats(tok_a: torch.Tensor, tok_b: torch.Tensor | None) -> torch.Tensor:
        n_imgs, n_p, _ = tok_a.shape
        s_p = int(round(math.sqrt(n_p)))
        out = []
        for s0 in range(0, n_imgs, 32):
            xa = tok_a[s0 : s0 + 32].to(device=device, dtype=torch.float32)
            za = ((xa - mu_a) @ proj_a).transpose(1, 2).reshape(-1, c_each, s_p, s_p)
            za = F.adaptive_avg_pool2d(za, (grid_size, grid_size))
            if is_dual and tok_b is not None and proj_b is not None and mu_b is not None:
                xb = tok_b[s0 : s0 + 32].to(device=device, dtype=torch.float32)
                sb = int(round(math.sqrt(tok_b.shape[1])))
                zb = ((xb - mu_b) @ proj_b).transpose(1, 2).reshape(-1, c_each, sb, sb)
                zb = F.adaptive_avg_pool2d(zb, (grid_size, grid_size))
                za = torch.cat([za, zb], dim=1)
            out.append(za)
        return torch.cat(out, dim=0)

    b_grid = _grid_feats(build_a, build_b)
    c_tot = b_grid.shape[1]
    proto = b_grid.mean(dim=0)  # (c_tot, G, G)
    proto_flat = proto.reshape(c_tot, -1)
    psc = (proto_flat.abs().amax(dim=1) / 127.0).clamp_min(1e-7)
    pq = (proto_flat / psc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    proto_hat = (pq.float() * psc.unsqueeze(1)).reshape(c_tot, grid_size, grid_size)

    c_grid = _grid_feats(cal_a, cal_b)
    d_cal = _score_pos_grid(c_grid, proto_hat, radius=window_radius)  # (N_c, G, G)

    max_c = d_cal.amax(dim=0)  # (G, G) — 100% normal ceiling on held-out calibration!
    q50_c = torch.quantile(d_cal, 0.50, dim=0)
    spread_c = (max_c - q50_c).clamp_min(1e-4)
    spread_floor = 0.35 * torch.median(spread_c).clamp_min(1e-4)
    spread_eff = spread_c.clamp_min(float(spread_floor.item()))

    glob_var = (c_grid - c_grid.mean(dim=(0, 2, 3), keepdim=True)).square().sum(dim=1).mean().clamp_min(1e-6)
    pos_mse = d_cal.square().mean()
    r2_shift = float((1.0 - pos_mse / glob_var).clamp(0.0, 1.0).item())
    raw_gate = max(0.0, min(1.0, (r2_shift - 0.50) / 0.30))
    # Finite-sample guard: per-cell max_c over 196 cells under-estimates normal ceiling when N_cal is small.
    gate = raw_gate if len(cal_a) >= min_cal_samples else 0.0

    cell_cal = torch.stack([max_c, spread_eff], dim=0)  # (2, G, G)
    stats = np.array([float(r2_shift), float(gate), float(window_radius), float(1 if is_dual else 0)], dtype=np.float32)

    res = {
        "pos_pk_a": pk_a,
        "pos_sc_a": sc_a,
        "pos_mu_a": np.ascontiguousarray(sp_a.mu.numpy().astype(np.float16)),
        "pos_proto": np.ascontiguousarray(pq.reshape(c_tot, grid_size, grid_size).cpu().numpy()),
        "pos_psc": np.ascontiguousarray(psc.cpu().numpy().astype(np.float16)),
        "pos_ccal": np.ascontiguousarray(cell_cal.cpu().numpy().astype(np.float16)),
        "pos_stats": stats,
    }
    if is_dual and sp_b is not None and pk_b is not None and sc_b is not None:
        res["pos_pk_b"] = pk_b
        res["pos_sc_b"] = sc_b
        res["pos_mu_b"] = np.ascontiguousarray(sp_b.mu.numpy().astype(np.float16))
    return res


def load_v11_bank(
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
            head["ctx_mu"] = (
                torch.as_tensor(extra[f"ctx_mu_{idx}"], device=device, dtype=torch.float32)
                if f"ctx_mu_{idx}" in extra
                else head["mu"]
            )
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
        mu_a = (
            torch.as_tensor(extra["pos_mu_a"], device=device, dtype=torch.float32)
            if "pos_mu_a" in extra
            else ld["heads"][0]["mu"]
        )
        dim0 = int(mu_a.shape[0])
        if dim0 not in c_d_cache:
            c_d_cache[dim0] = dct2_matrix(dim0, device=device, dtype=torch.float32)
        p_a = c_d_cache[dim0].T @ unpack_dequant_int4_columns(extra["pos_pk_a"], extra["pos_sc_a"], dim0, device)
        pq = torch.as_tensor(extra["pos_proto"], device=device, dtype=torch.float32)
        psc = torch.as_tensor(extra["pos_psc"], device=device, dtype=torch.float32)
        ph = {
            "mu_a": mu_a,
            "proj_a": p_a,
            "proto": pq * psc[:, None, None],
            "ccal": torch.as_tensor(extra["pos_ccal"], device=device, dtype=torch.float32),
            "stats": extra["pos_stats"].astype(np.float32),
        }
        if "pos_pk_b" in extra:
            ph["mu_b"] = torch.as_tensor(extra["pos_mu_b"], device=device, dtype=torch.float32)
            ph["proj_b"] = c_d_cache[dim0].T @ unpack_dequant_int4_columns(extra["pos_pk_b"], extra["pos_sc_b"], dim0, device)
        ld["pos_head"] = ph
    else:
        ld["pos_head"] = None

    if "gh_stats" in extra:
        dim_g = int(extra["gh_mu_d2"].shape[0])
        gh = {
            "mu_d2": torch.as_tensor(extra["gh_mu_d2"], device=device, dtype=torch.float32),
            "proj_d2": unpack_dequant_int4_columns(extra["gh_pk_d2"], extra["gh_sc_d2"], dim_g, device),
            "stats": extra["gh_stats"].astype(np.float32),
        }
        if "gh_mu_e2" in extra:
            gh["mu_e2"] = torch.as_tensor(extra["gh_mu_e2"], device=device, dtype=torch.float32)
            gh["proj_e2"] = unpack_dequant_int4_columns(extra["gh_pk_e2"], extra["gh_sc_e2"], dim_g, device)
        if "gh_mu_d3" in extra:
            gh["mu_d3"] = torch.as_tensor(extra["gh_mu_d3"], device=device, dtype=torch.float32)
            gh["proj_d3"] = unpack_dequant_int4_columns(extra["gh_pk_d3"], extra["gh_sc_d3"], dim_g, device)
        ld["global_head"] = gh
    else:
        ld["global_head"] = None
    return ld


@torch.no_grad()
def _compute_scale_components_v11(
    tok_res: torch.Tensor,
    tok_ctx: torch.Tensor | None,
    head: dict,
    device: torch.device,
    *,
    soft_k2: bool = False,
    batch_size: int = 32,
) -> torch.Tensor:
    n_imgs, n_p, dim = tok_res.shape
    s_p = int(round(math.sqrt(n_p)))
    mu, q_mat, m = head["mu"], head["Q"], head["m"]
    has_ctx = head["ctx_proj"] is not None and tok_ctx is not None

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
            assert tok_ctx is not None
            xc = tok_ctx[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            zc = (xc - head["ctx_mu"]) @ head["ctx_proj"]
            centers = head["ctx_centers"]
            csq = head["ctx_centers_sq"]
            d2 = (zc.square().sum(dim=1, keepdim=True) + csq.unsqueeze(0) - 2.0 * (zc @ centers.T)).clamp_min(0.0)
            if soft_k2 and centers.shape[0] >= 2:
                vals, ids = d2.topk(2, dim=1, largest=False)
                d_s = vals.sqrt()
                if head["ctx_rad"] is not None:
                    d_s = d_s / head["ctx_rad"][ids]
                nearest = 0.65 * d_s[:, 0] + 0.35 * d_s[:, 1]
            else:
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
def score_v11_bank(
    res_tokens_per_scale: list[torch.Tensor],
    ctx_tokens_per_scale: list[torch.Tensor | None],
    loaded_bank: dict,
    device: torch.device,
    *,
    pos_tok_a: torch.Tensor | None = None,
    pos_tok_b: torch.Tensor | None = None,
    v2_deep: torch.Tensor | None = None,
    v2_early: torch.Tensor | None = None,
    v3_deep: torch.Tensor | None = None,
    ctx_weights: tuple[float, ...],
    soft_k2: bool = False,
    pos_weight: float = 0.50,
    pos_max_mult: float = 1.05,
    maxboost_w: float = 0.0,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    sw = loaded_bank["header"]["sw"]

    scale_maps = []
    for tr, tc, cw, head in zip(res_tokens_per_scale, ctx_tokens_per_scale, ctx_weights, heads, strict=True):
        raw = _compute_scale_components_v11(tr, tc, head, device, soft_k2=soft_k2, batch_size=batch_size)
        qc = head["qcal"]
        center = qc[0].view(1, -1, 1, 1)
        spread = qc[1].view(1, -1, 1, 1)
        std_parts = (raw - center) / spread
        combined = (
            (1.0 - cw) * std_parts[:, 0] + cw * std_parts[:, 1]
            if std_parts.shape[1] == 2
            else std_parts[:, 0]
        )
        up = F.interpolate(combined.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        scale_maps.append(up)

    heatmap = sum(float(w) * m for w, m in zip(sw, scale_maps, strict=True))

    if maxboost_w > 0.0 and len(scale_maps) >= 3:
        # Fine-scale max-agreement boost between DINOv2 @ 784 (idx 1) & DINOv3 @ 896 (idx 2)
        heatmap = heatmap + maxboost_w * torch.maximum(scale_maps[1], scale_maps[2])

    ph = loaded_bank["pos_head"]
    if ph is not None and pos_weight > 0.0 and pos_tok_a is not None:
        _, gate, rad_f, is_dual_f = (float(v) for v in ph["stats"])
        is_dual = is_dual_f > 0.5
        if gate > 1e-4:
            n_imgs, n_p, _ = pos_tok_a.shape
            s_p = int(round(math.sqrt(n_p)))
            g = ph["proto"].shape[-1]
            c_a = ph["proj_a"].shape[1]
            p_chunks = []
            for s0 in range(0, n_imgs, batch_size):
                xa = pos_tok_a[s0 : s0 + batch_size].to(device=device, dtype=torch.float32)
                za = ((xa - ph["mu_a"]) @ ph["proj_a"]).transpose(1, 2).reshape(-1, c_a, s_p, s_p)
                za = F.adaptive_avg_pool2d(za, (g, g))
                if is_dual and pos_tok_b is not None and "proj_b" in ph:
                    xb = pos_tok_b[s0 : s0 + batch_size].to(device=device, dtype=torch.float32)
                    sb = int(round(math.sqrt(pos_tok_b.shape[1])))
                    cb = ph["proj_b"].shape[1]
                    zb = ((xb - ph["mu_b"]) @ ph["proj_b"]).transpose(1, 2).reshape(-1, cb, sb, sb)
                    zb = F.adaptive_avg_pool2d(zb, (g, g))
                    za = torch.cat([za, zb], dim=1)
                p_chunks.append(_score_pos_grid(za, ph["proto"], radius=int(round(rad_f))))
            d_pos = torch.cat(p_chunks, dim=0)
            max_c = ph["ccal"][0].unsqueeze(0)
            spr_c = ph["ccal"][1].unsqueeze(0)
            excess = F.relu((d_pos - pos_max_mult * max_c) / spr_c)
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
def encode_v11_bank(
    res_spectra: list[PCASpectrum],
    ctx_spectra: list[PCASpectrum | None],
    build_res_toks: list[torch.Tensor],
    build_ctx_toks: list[torch.Tensor | None],
    cal_res_toks: list[torch.Tensor],
    cal_ctx_toks: list[torch.Tensor | None],
    *,
    pos_sp_a: PCASpectrum | None = None,
    pos_build_a: torch.Tensor | None = None,
    pos_cal_a: torch.Tensor | None = None,
    pos_sp_b: PCASpectrum | None = None,
    pos_build_b: torch.Tensor | None = None,
    pos_cal_b: torch.Tensor | None = None,
    build_v2_d: torch.Tensor | None = None,
    build_v2_e: torch.Tensor | None = None,
    build_v3_d: torch.Tensor | None = None,
    cal_v2_d: torch.Tensor | None = None,
    cal_v2_e: torch.Tensor | None = None,
    cal_v3_d: torch.Tensor | None = None,
    scale_weights: tuple[float, ...],
    alloc_weights: tuple[float, ...],
    ctx_weights: tuple[float, ...],
    ctx_dims: int = 32,
    n_centers: int = 512,
    use_radnorm: bool = True,
    soft_k2: bool = False,
    use_pos_head: bool = True,
    pos_weight: float = 0.50,
    pos_max_mult: float = 1.05,
    maxboost_w: float = 0.0,
    whiten_beta: float = 0.5,
    whiten_alpha: float = 0.5,
    use_ghead: bool = True,
    use_v3_ghead: bool = True,
    gh_ks: tuple[int, int, int] = (8, 6, 8),
    budget_bytes: int = 256 * 1024,
    device: torch.device,
) -> dict:
    n_scales = len(res_spectra)
    use_qr = whiten_beta <= 0.0

    fixed_extras: dict[str, np.ndarray] = {}
    has_ctx_flags: list[bool] = []
    for idx, (spc, btok) in enumerate(zip(ctx_spectra, build_ctx_toks, strict=True)):
        if spc is not None and btok is not None:
            cc = fit_radnorm_coreset_context(
                spc, btok, ctx_dims=ctx_dims, n_centers=n_centers, use_radnorm=use_radnorm, device=device
            )
            for k, v in cc.items():
                fixed_extras[f"{k}_{idx}"] = v
            has_ctx_flags.append(True)
        else:
            has_ctx_flags.append(False)

    if use_pos_head and pos_sp_a is not None and pos_build_a is not None and pos_cal_a is not None:
        ph = fit_maxcal_pos_head(
            pos_sp_a, pos_build_a, pos_cal_a,
            sp_b=pos_sp_b, build_b=pos_build_b, cal_b=pos_cal_b,
            device=device,
        )
        fixed_extras.update(ph)

    template_extras: dict[str, np.ndarray] = dict(fixed_extras)
    if whiten_beta > 0.0:
        for idx, sp in enumerate(res_spectra):
            template_extras[f"col_w_{idx}"] = np.ones((sp.k_minor,), dtype=np.float16)
    for idx, hc in enumerate(has_ctx_flags):
        template_extras[f"qcal_{idx}"] = np.ones((2, 2 if hc else 1), dtype=np.float16)

    if use_ghead and build_v2_d is not None and build_v2_e is not None:
        dim_g = int(build_v2_d.shape[1])
        kd2 = min(gh_ks[0], max(1, len(build_v2_d) - 1), dim_g - 1)
        ke2 = min(gh_ks[1], max(1, len(build_v2_e) - 1), dim_g - 1)
        template_extras["gh_mu_d2"] = np.zeros((dim_g,), dtype=np.float16)
        template_extras["gh_pk_d2"] = np.zeros((dim_g // 2, kd2), dtype=np.uint8)
        template_extras["gh_sc_d2"] = np.ones((kd2,), dtype=np.float16)
        template_extras["gh_mu_e2"] = np.zeros((dim_g,), dtype=np.float16)
        template_extras["gh_pk_e2"] = np.zeros((dim_g // 2, ke2), dtype=np.uint8)
        template_extras["gh_sc_e2"] = np.ones((ke2,), dtype=np.float16)
        if use_v3_ghead and build_v3_d is not None:
            kd3 = min(gh_ks[2], max(1, len(build_v3_d) - 1), dim_g - 1)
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

        for idx, (sp, cap, hc) in enumerate(zip(res_spectra, cur_caps, has_ctx_flags, strict=True)):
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
                qcal_overrides[idx] if qcal_overrides is not None else np.ones((2, 2 if hc else 1), dtype=np.float16)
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

    ld0 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)
    qcal_list = []
    for cr, cc, head in zip(cal_res_toks, cal_ctx_toks, ld0["heads"], strict=True):
        raw_cal = _compute_scale_components_v11(cr, cc, head, device, soft_k2=soft_k2, batch_size=32)
        qcal_list.append(fit_pooled_qcal(raw_cal))
    del ld0
    raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list)

    if use_ghead and build_v2_d is not None and build_v2_e is not None and cal_v2_d is not None and cal_v2_e is not None:
        ld1 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)
        _, cal_hm = score_v11_bank(
            cal_res_toks, cal_ctx_toks, ld1, device,
            pos_tok_a=pos_cal_a, pos_tok_b=pos_cal_b,
            ctx_weights=ctx_weights, soft_k2=soft_k2,
            pos_weight=pos_weight, pos_max_mult=pos_max_mult, maxboost_w=maxboost_w,
        )
        gh_dict = fit_global_head_v3_int4(
            build_v2_d, build_v2_e, build_v3_d if use_v3_ghead else None,
            cal_v2_d, cal_v2_e, cal_v3_d if use_v3_ghead else None,
            cal_hm, device, k_d2=gh_ks[0], k_e2=gh_ks[1], k_d3=gh_ks[2],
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


def run_category_v11(
    dataset: str,
    category: str,
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    enc_cnn: torch.nn.Module,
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
    bf = extract_v11_features(build_paths, enc_v2, enc_v3, enc_cnn, device, pp, batch_size=batch_size)
    cf = extract_v11_features(cal_paths, enc_v2, enc_v3, enc_cnn, device, pp, batch_size=batch_size)
    tf = extract_v11_features(test_paths, enc_v2, enc_v3, enc_cnn, device, pp, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v3_448 = fit_pca_spectrum(bf["v3_448"], device=device)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_v3_896 = fit_pca_spectrum(bf["v3_896"], device=device)
    sp_cnn = fit_pca_spectrum(bf["cnn_448"], device=device)

    # Coarse-only 3x3 smoothed v2_392 (keeps fine 56x56 scales 100% sharp!)
    bf_nb392 = smooth_tokens_3x3(bf["v2_392"], 0.6)
    cf_nb392 = smooth_tokens_3x3(cf["v2_392"], 0.6)
    tf_nb392 = smooth_tokens_3x3(tf["v2_392"], 0.6)
    sp_nb392 = fit_pca_spectrum(bf_nb392, device=device)

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _run_arm(tag: str, **kw) -> None:
        t_e = perf_counter()
        enc = encode_v11_bank(
            kw["rs"], kw["cs"], kw["br"], kw["bc"], kw["cr"], kw["cc"],
            pos_sp_a=kw.get("pos_sp_a"), pos_build_a=kw.get("pos_ba"), pos_cal_a=kw.get("pos_ca"),
            pos_sp_b=kw.get("pos_sp_b"), pos_build_b=kw.get("pos_bb"), pos_cal_b=kw.get("pos_cb"),
            build_v2_d=bf["v2_deep"], build_v2_e=bf["v2_early"], build_v3_d=bf["v3_deep"],
            cal_v2_d=cf["v2_deep"], cal_v2_e=cf["v2_early"], cal_v3_d=cf["v3_deep"],
            scale_weights=kw["sw"], alloc_weights=kw["aw"], ctx_weights=kw["cw"],
            ctx_dims=32, n_centers=512, use_radnorm=True,
            soft_k2=kw.get("soft_k2", False),
            use_pos_head=kw.get("use_pos", True),
            pos_weight=kw.get("pos_w", 0.50), pos_max_mult=kw.get("pos_mult", 1.05),
            maxboost_w=kw.get("maxboost_w", 0.0),
            whiten_beta=kw.get("wb", 0.5), whiten_alpha=0.5,
            use_ghead=kw.get("use_gh", True), use_v3_ghead=kw.get("use_v3gh", True),
            gh_ks=kw.get("gh_ks", (8, 6, 8)),
            budget_bytes=256 * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v11_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v11_bank(
            kw["tr"], kw["tc"], ld, device,
            pos_tok_a=kw.get("pos_ta"), pos_tok_b=kw.get("pos_tb"),
            v2_deep=tf["v2_deep"], v2_early=tf["v2_early"], v3_deep=tf["v3_deep"],
            ctx_weights=kw["cw"], soft_k2=kw.get("soft_k2", False),
            pos_weight=kw.get("pos_w", 0.50), pos_max_mult=kw.get("pos_mult", 1.05),
            maxboost_w=kw.get("maxboost_w", 0.0), batch_size=32,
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

    rs3 = [sp_v2_392, sp_v2_784, sp_v3_896]
    cs3_cnb = [sp_nb392, sp_v2_784, sp_v3_896]
    br3 = [bf["v2_392"], bf["v2_784"], bf["v3_896"]]
    bc3_cnb = [bf_nb392, bf["v2_784"], bf["v3_896"]]
    cr3 = [cf["v2_392"], cf["v2_784"], cf["v3_896"]]
    cc3_cnb = [cf_nb392, cf["v2_784"], cf["v3_896"]]
    tr3 = [tf["v2_392"], tf["v2_784"], tf["v3_896"]]
    tc3_cnb = [tf_nb392, tf["v2_784"], tf["v3_896"]]

    # 1. Surgical base: coarse-only ctx3x3 + scale-adaptive ctx_w=(0.28,0.16,0.16) + max_cal*1.05 pos + lean gh
    _run_arm(
        "V11_surgical_base_256k",
        rs=rs3, cs=cs3_cnb, br=br3, bc=bc3_cnb, cr=cr3, cc=cc3_cnb, tr=tr3, tc=tc3_cnb,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        sw=(0.20, 0.35, 0.45), aw=(0.20, 0.35, 0.45), cw=(0.28, 0.16, 0.16),
        pos_w=0.45, pos_mult=1.05,
    )
    # 2. Stronger max_cal*1.00 pos_w=0.65
    _run_arm(
        "V11_maxcal_pos_strong_256k",
        rs=rs3, cs=cs3_cnb, br=br3, bc=bc3_cnb, cr=cr3, cc=cc3_cnb, tr=tr3, tc=tc3_cnb,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        sw=(0.20, 0.35, 0.45), aw=(0.20, 0.35, 0.45), cw=(0.28, 0.16, 0.16),
        pos_w=0.65, pos_mult=1.00,
    )
    # 3. Dual-backbone 14x14 Positional Head (v2_392 + v3_448)
    _run_arm(
        "V11_dual_pos_256k",
        rs=rs3, cs=cs3_cnb, br=br3, bc=bc3_cnb, cr=cr3, cc=cc3_cnb, tr=tr3, tc=tc3_cnb,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        pos_sp_b=sp_v3_448, pos_bb=bf["v3_448"], pos_cb=cf["v3_448"], pos_tb=tf["v3_448"],
        sw=(0.20, 0.35, 0.45), aw=(0.20, 0.35, 0.45), cw=(0.28, 0.16, 0.16),
        pos_w=0.65, pos_mult=1.00,
    )
    # 4. Fine-scale Max-Agreement Boost (+0.15 * max(z_v2_784, z_v3_896))
    _run_arm(
        "V11_maxboost_256k",
        rs=rs3, cs=cs3_cnb, br=br3, bc=bc3_cnb, cr=cr3, cc=cc3_cnb, tr=tr3, tc=tc3_cnb,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        sw=(0.20, 0.35, 0.45), aw=(0.20, 0.35, 0.45), cw=(0.28, 0.16, 0.16),
        pos_w=0.65, pos_mult=1.00, maxboost_w=0.15,
    )
    # 5. Soft Top-2 k-NN (0.65*d1 + 0.35*d2)
    _run_arm(
        "V11_softk2_256k",
        rs=rs3, cs=cs3_cnb, br=br3, bc=bc3_cnb, cr=cr3, cc=cc3_cnb, tr=tr3, tc=tc3_cnb,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        sw=(0.20, 0.35, 0.45), aw=(0.20, 0.35, 0.45), cw=(0.28, 0.16, 0.16),
        pos_w=0.65, pos_mult=1.00, soft_k2=True,
    )
    # 6. No-pos clean reference (isolates exact surgical gain WITHOUT pos_head!)
    _run_arm(
        "V11_surgical_nopos_256k",
        rs=rs3, cs=cs3_cnb, br=br3, bc=bc3_cnb, cr=cr3, cc=cc3_cnb, tr=tr3, tc=tc3_cnb,
        sw=(0.20, 0.35, 0.45), aw=(0.20, 0.35, 0.45), cw=(0.28, 0.16, 0.16),
        use_pos=False, pos_w=0.0,
    )
    # 7. Standalone CNN WideResNet50 control
    _run_arm(
        "V11_cnn_wrn50_only_256k",
        rs=[sp_cnn], cs=[sp_cnn], br=[bf["cnn_448"]], bc=[bf["cnn_448"]],
        cr=[cf["cnn_448"]], cc=[cf["cnn_448"]], tr=[tf["cnn_448"]], tc=[tf["cnn_448"]],
        sw=(1.0,), aw=(1.0,), cw=(0.18,), use_pos=False, pos_w=0.0, use_gh=False,
    )
    # 8. Tri-Hybrid ViT+CNN (w_cnn=0.12, S_minor only on CNN ~25 KiB!)
    rs4 = [sp_v2_392, sp_v2_784, sp_v3_896, sp_cnn]
    cs4 = [sp_nb392, sp_v2_784, sp_v3_896, None]
    br4 = [bf["v2_392"], bf["v2_784"], bf["v3_896"], bf["cnn_448"]]
    bc4 = [bf_nb392, bf["v2_784"], bf["v3_896"], None]
    cr4 = [cf["v2_392"], cf["v2_784"], cf["v3_896"], cf["cnn_448"]]
    cc4 = [cf_nb392, cf["v2_784"], cf["v3_896"], None]
    tr4 = [tf["v2_392"], tf["v2_784"], tf["v3_896"], tf["cnn_448"]]
    tc4 = [tf_nb392, tf["v2_784"], tf["v3_896"], None]
    _run_arm(
        "V11_trihybrid_cnn12_256k",
        rs=rs4, cs=cs4, br=br4, bc=bc4, cr=cr4, cc=cc4, tr=tr4, tc=tc4,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        sw=(0.18, 0.30, 0.40, 0.12), aw=(0.18, 0.30, 0.37, 0.15), cw=(0.28, 0.16, 0.16, 0.0),
        pos_w=0.65, pos_mult=1.00,
    )
    # 9. Tri-Hybrid ViT+CNN (w_cnn=0.20) + Dual PosHead + MaxBoost
    _run_arm(
        "V11_trihybrid_cnn20_full_256k",
        rs=rs4, cs=cs4, br=br4, bc=bc4, cr=cr4, cc=cc4, tr=tr4, tc=tc4,
        pos_sp_a=sp_v2_392, pos_ba=bf["v2_392"], pos_ca=cf["v2_392"], pos_ta=tf["v2_392"],
        pos_sp_b=sp_v3_448, pos_bb=bf["v3_448"], pos_cb=cf["v3_448"], pos_tb=tf["v3_448"],
        sw=(0.16, 0.28, 0.36, 0.20), aw=(0.16, 0.28, 0.36, 0.20), cw=(0.28, 0.16, 0.16, 0.0),
        pos_w=0.65, pos_mult=1.00, maxboost_w=0.15,
    )

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del bf, cf, tf, bf_nb392, cf_nb392, tf_nb392, evaluator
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

    out_dir = ROOT / f"outputs_v11_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)
    enc_cnn = load_offline_wrn50_l12(ENC_WRN50_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v11(ds, cat, enc_v2, enc_v3, enc_cnn, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
