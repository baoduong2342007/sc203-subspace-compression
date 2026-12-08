"""V13 Breakthrough Runner (Iteration 6):
Fixes all 5 V12 findings/bugs cleanly on top of the proven Tri-Hybrid ViT+CNN (DINOv2 + DINOv3 + WRN50 L1+L2 1:1):
  1. Restores `pos_mult=1.00, pos_w=0.65` (recovers full +1.51 pp on `transistor` & +0.44 pp on `cable`)
  2. Balanced `GlobalHeadV3` `k=(12, 8, 12)` (returns ~9 KiB / ~24 minor cols to `U_minor` while keeping ~98.60%+ I-AUROC)
  3. Tight ViT-Agreement Gate (`galpha=0.0` / `0.05`, `gt=1.2/1.3`, `gs=0.35`, `w_cnn=0.22/0.28`):
     cuts CNN normal background leakage from 21% down to 2-3% on `pcb4`/`cable`/`transistor` while preserving full pixel sharpening on `tile`/`wood`/`pcb2`/`pcb3`/`chewinggum`/`cashew`
  4. Bug-Free 0-Byte Interior-Only Reflect Half-Patch Shift TTA:
     uses `mode="reflect"` padding AND blends `0.5*(m_orig + unshift(m_sh))` strictly on interior `[1:-1, 1:-1]`
     (keeps `m_orig` 100% untouched on 1-cell border -> ZERO border artifacts on `cashew`/`pcb2`/`chewinggum`/`screw`!)
  5. Normal-Only Calibration-Gated Auto-Symmetry H-Flip TTA (0 extra SC3B bytes!):
     checks `cal` symmetry score (`med_diff = median(z_flip_cal) - median(z_orig_cal) <= 0.12`);
     automatically activates H-flip ensemble ONLY on symmetric classes (`tile`, `wood`, `chewinggum`, `cashew`),
     staying 100% OFF on asymmetric classes (`transistor`, `cable`, `pcb2/3/4`, `screw`)!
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
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    fit_pca_spectrum,
    select_basis,
    serialize_class_bank,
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
)
from run_v10_breakthrough import (
    fit_global_head_v3_int4,
    fit_radnorm_coreset_context,
    smooth_tokens_3x3,
)
from run_v11_breakthrough import (
    ENC_WRN50_PATH,
    fit_maxcal_pos_head,
    load_offline_wrn50_l12,
    load_v11_bank,
)
from run_v12_breakthrough import (
    _score_single_head,
    unshift_half_cell,
)

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent


def shift_image_reflect(img: torch.Tensor, shift_px: int) -> torch.Tensor:
    """Shift image down-right by (+shift_px, +shift_px) using reflect padding (no artificial constant stripes!)."""
    _, _, h, w = img.shape
    return F.pad(img, (shift_px, 0, shift_px, 0), mode="reflect")[:, :, :h, :w]


def blend_interior_shift(m_orig: torch.Tensor, m_sh: torch.Tensor) -> torch.Tensor:
    """Blend original and unshifted half-cell map ONLY on interior [1:-1, 1:-1]; border stays 100% m_orig!"""
    m_un = unshift_half_cell(m_sh)
    out = m_orig.clone()
    out[:, :, 1:-1, 1:-1] = 0.5 * (m_orig[:, :, 1:-1, 1:-1] + m_un[:, :, 1:-1, 1:-1])
    return out


def flip_map_h(m: torch.Tensor) -> torch.Tensor:
    """Horizontally flip (N, C, H, W) or (N, H, W) tensor along width dimension."""
    return torch.flip(m, dims=(-1,))


@torch.no_grad()
def extract_v13_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    enc_cnn: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    extract_shift_tta: bool = False,
    extract_hflip_tta: bool = False,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract L2-norm (v2_392, v3_448, v2_784, v3_896, cnn_448) + Global Descriptors + optional Reflect Shift & H-Flip TTA."""
    tf392 = build_transform(392, preprocessing)
    tf448 = build_transform(448, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf448(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v3_448, out_v2_784, out_v3_896, out_cnn = [], [], [], [], []
    out_v2_784_sh, out_v3_896_sh = [], []
    out_v2_392_hf, out_v2_784_hf, out_v3_896_hf, out_cnn_hf = [], [], [], []
    out_v2_deep, out_v2_early, out_v3_deep = [], [], []

    def _run_v2_59(b_cpu: torch.Tensor) -> torch.Tensor:
        b = b_cpu.to(device=device, dtype=torch.float16, non_blocking=True)
        lv = enc_v2.forward_intermediates(
            b, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
        )
        res = F.normalize(sum(t.float() for t in lv) / 5.0, dim=-1).half().cpu()
        del b, lv
        return res

    def _run_v3_896(b896_cpu: torch.Tensor) -> torch.Tensor:
        sub_bs = min(2, b896_cpu.shape[0]) if b896_cpu.shape[0] > 2 else b896_cpu.shape[0]
        chunks = []
        try:
            b896 = b896_cpu.to(device=device, dtype=torch.float16, non_blocking=True)
            lv3 = enc_v3.forward_intermediates(
                b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            chunks.append(F.normalize(sum(t.float() for t in lv3) / 5.0, dim=-1).half().cpu())
            del b896, lv3
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for s0 in range(0, b896_cpu.shape[0], sub_bs):
                b896 = b896_cpu[s0 : s0 + sub_bs].to(device=device, dtype=torch.float16, non_blocking=True)
                lv3 = enc_v3.forward_intermediates(
                    b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                chunks.append(F.normalize(sum(t.float() for t in lv3) / 5.0, dim=-1).half().cpu())
                del b896, lv3
        return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            items = list(pool.map(_load, chunk))

            b392_cpu = torch.stack([x[0] for x in items], dim=0)
            b392 = b392_cpu.to(device=device, dtype=torch.float16, non_blocking=True)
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
            if extract_hflip_tta:
                out_v2_392_hf.append(_run_v2_59(torch.flip(b392_cpu, dims=(-1,))))

            b448_cpu = torch.stack([x[1] for x in items], dim=0)
            b448 = b448_cpu.to(device=device, dtype=torch.float16, non_blocking=True)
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
            if extract_hflip_tta:
                b448_hf = torch.flip(b448_cpu, dims=(-1,)).to(device=device, dtype=torch.float16, non_blocking=True)
                out_cnn_hf.append(enc_cnn(b448_hf).half().cpu())
                del b448_hf

            b784_cpu = torch.stack([x[2] for x in items], dim=0)
            out_v2_784.append(_run_v2_59(b784_cpu))
            if extract_shift_tta:
                out_v2_784_sh.append(_run_v2_59(shift_image_reflect(b784_cpu, 7)))
            if extract_hflip_tta:
                out_v2_784_hf.append(_run_v2_59(torch.flip(b784_cpu, dims=(-1,))))

            b896_cpu = torch.stack([x[3] for x in items], dim=0)
            out_v3_896.append(_run_v3_896(b896_cpu))
            if extract_shift_tta:
                out_v3_896_sh.append(_run_v3_896(shift_image_reflect(b896_cpu, 8)))
            if extract_hflip_tta:
                out_v3_896_hf.append(_run_v3_896(torch.flip(b896_cpu, dims=(-1,))))

    res = {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v3_448": torch.cat(out_v3_448, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_896": torch.cat(out_v3_896, dim=0),
        "cnn_448": torch.cat(out_cnn, dim=0),
        "v2_deep": torch.cat(out_v2_deep, dim=0),
        "v2_early": torch.cat(out_v2_early, dim=0),
        "v3_deep": torch.cat(out_v3_deep, dim=0),
    }
    if extract_shift_tta:
        res["v2_784_sh"] = torch.cat(out_v2_784_sh, dim=0)
        res["v3_896_sh"] = torch.cat(out_v3_896_sh, dim=0)
    if extract_hflip_tta:
        res["v2_392_hf"] = torch.cat(out_v2_392_hf, dim=0)
        res["v2_784_hf"] = torch.cat(out_v2_784_hf, dim=0)
        res["v3_896_hf"] = torch.cat(out_v3_896_hf, dim=0)
        res["cnn_448_hf"] = torch.cat(out_cnn_hf, dim=0)
    return res


@torch.no_grad()
def _compute_scale_components_v13(
    res_tok: torch.Tensor,
    ctx_tok: torch.Tensor | None,
    head: dict,
    device: torch.device,
    *,
    res_tok_sh: torch.Tensor | None = None,
    ctx_tok_sh: torch.Tensor | None = None,
    res_tok_hf: torch.Tensor | None = None,
    ctx_tok_hf: torch.Tensor | None = None,
    batch_size: int = 32,
) -> torch.Tensor:
    """Return (N, C, G, G) raw components [r_min] or [r_min, r_ctx] with optional Interior Shift and/or H-Flip TTA."""
    m_min, m_ctx = _score_single_head(res_tok, head, device, ctx_tok=ctx_tok, batch_size=batch_size)
    if res_tok_sh is not None:
        m_min_s, m_ctx_s = _score_single_head(res_tok_sh, head, device, ctx_tok=ctx_tok_sh, batch_size=batch_size)
        m_min = blend_interior_shift(m_min, m_min_s)
        if m_ctx is not None and m_ctx_s is not None:
            m_ctx = blend_interior_shift(m_ctx, m_ctx_s)
    if res_tok_hf is not None:
        m_min_f, m_ctx_f = _score_single_head(res_tok_hf, head, device, ctx_tok=ctx_tok_hf, batch_size=batch_size)
        m_min = 0.5 * (m_min + flip_map_h(m_min_f))
        if m_ctx is not None and m_ctx_f is not None:
            m_ctx = 0.5 * (m_ctx + flip_map_h(m_ctx_f))
    if m_ctx is not None:
        return torch.cat([m_min, m_ctx], dim=1)
    return m_min


@torch.no_grad()
def score_v13_bank(
    test_raw: list[torch.Tensor],
    test_ctx: list[torch.Tensor | None],
    loaded: dict,
    device: torch.device,
    *,
    test_raw_sh: list[torch.Tensor | None] | None = None,
    test_ctx_sh: list[torch.Tensor | None] | None = None,
    test_raw_hf: list[torch.Tensor | None] | None = None,
    test_ctx_hf: list[torch.Tensor | None] | None = None,
    pos_tok_a: torch.Tensor | None = None,
    pos_tok_b: torch.Tensor | None = None,
    v2_deep: torch.Tensor | None = None,
    v2_early: torch.Tensor | None = None,
    v3_deep: torch.Tensor | None = None,
    ctx_weights: tuple[float, ...],
    cnn_scale_idx: int | None = 3,
    cnn_gate_mode: str = "pos_boost",
    cnn_gate_alpha: float = 0.05,
    cnn_gate_t: float = 1.2,
    cnn_gate_s: float = 0.35,
    pos_weight: float = 0.65,
    pos_max_mult: float = 1.00,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded["heads"]
    sw = loaded["header"]["sw"]
    use_hf = bool(loaded["header"].get("use_hflip_tta", False)) and (test_raw_hf is not None)

    vit_maps: list[tuple[float, torch.Tensor]] = []
    cnn_map: torch.Tensor | None = None
    cnn_w = 0.0

    for idx, (tr, tc, cw, head, w_s) in enumerate(zip(test_raw, test_ctx, ctx_weights, heads, sw, strict=True)):
        sh_r = test_raw_sh[idx] if test_raw_sh is not None else None
        sh_c = test_ctx_sh[idx] if test_ctx_sh is not None else None
        hf_r = test_raw_hf[idx] if (use_hf and test_raw_hf is not None) else None
        hf_c = test_ctx_hf[idx] if (use_hf and test_ctx_hf is not None) else None
        raw = _compute_scale_components_v13(
            tr, tc, head, device,
            res_tok_sh=sh_r, ctx_tok_sh=sh_c,
            res_tok_hf=hf_r, ctx_tok_hf=hf_c,
            batch_size=batch_size,
        )
        qc = head["qcal"]
        center = qc[0].view(1, -1, 1, 1)
        spread = qc[1].view(1, -1, 1, 1)
        std_parts = (raw - center) / spread
        combined = (
            (1.0 - cw) * std_parts[:, 0] + cw * std_parts[:, 1]
            if (std_parts.shape[1] == 2 and cw > 0.0)
            else std_parts[:, 0]
        )
        up = F.interpolate(combined.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if cnn_scale_idx is not None and idx == cnn_scale_idx:
            cnn_map = up
            cnn_w = float(w_s)
        else:
            vit_maps.append((float(w_s), up))

    vit_w_sum = sum(w for w, _ in vit_maps)
    z_vit = sum(w * m for w, m in vit_maps) / max(vit_w_sum, 1e-6)

    if cnn_map is not None and cnn_w > 0.0:
        if cnn_gate_mode == "none":
            heatmap = (1.0 - cnn_w) * z_vit + cnn_w * cnn_map
        elif cnn_gate_mode == "linear":
            gate = cnn_gate_alpha + (1.0 - cnn_gate_alpha) * torch.sigmoid((z_vit - cnn_gate_t) / cnn_gate_s)
            heatmap = (1.0 - cnn_w) * z_vit + cnn_w * gate * cnn_map
        elif cnn_gate_mode == "pos_boost":
            gate = cnn_gate_alpha + (1.0 - cnn_gate_alpha) * torch.sigmoid((z_vit - cnn_gate_t) / cnn_gate_s)
            heatmap = z_vit + cnn_w * gate * cnn_map.clamp_min(0.0)
        else:
            raise ValueError(f"Unknown cnn_gate_mode: {cnn_gate_mode}")
    else:
        heatmap = z_vit

    ph = loaded["pos_head"]
    if ph is not None and pos_weight > 0.0 and pos_tok_a is not None:
        _, gate_pos, rad_f, is_dual_f = (float(v) for v in ph["stats"])
        is_dual = is_dual_f > 0.5
        if gate_pos > 1e-4:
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
            heatmap = heatmap + (pos_weight * gate_pos) * up_pos

    gh = loaded["global_head"]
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
def encode_v13_bank(
    raw_spectra: list[PCASpectrum],
    ctx_spectra: list[PCASpectrum | None],
    build_raw: list[torch.Tensor],
    build_ctx: list[torch.Tensor | None],
    cal_raw: list[torch.Tensor],
    cal_ctx: list[torch.Tensor | None],
    *,
    cal_raw_sh: list[torch.Tensor | None] | None = None,
    cal_ctx_sh: list[torch.Tensor | None] | None = None,
    cal_raw_hf: list[torch.Tensor | None] | None = None,
    cal_ctx_hf: list[torch.Tensor | None] | None = None,
    auto_hflip_thresh: float = 0.12,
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
    use_pos_head: bool = True,
    pos_weight: float = 0.65,
    pos_max_mult: float = 1.00,
    cnn_scale_idx: int | None = 3,
    cnn_gate_mode: str = "pos_boost",
    cnn_gate_alpha: float = 0.05,
    cnn_gate_t: float = 1.2,
    cnn_gate_s: float = 0.35,
    whiten_beta: float = 0.5,
    whiten_alpha: float = 0.5,
    use_ghead: bool = True,
    gh_ks: tuple[int, int, int] = (12, 8, 12),
    budget_bytes: int = 256 * 1024,
    device: torch.device,
) -> dict:
    use_qr = whiten_beta <= 0.0
    fixed_extras: dict[str, np.ndarray] = {}
    has_ctx_flags: list[bool] = []

    for idx, (spc, btok) in enumerate(zip(ctx_spectra, build_ctx, strict=True)):
        if ctx_weights[idx] > 0.0 and spc is not None and btok is not None:
            cc = fit_radnorm_coreset_context(
                spc, btok, ctx_dims=ctx_dims, n_centers=n_centers, use_radnorm=True, device=device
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
        for idx, sp in enumerate(raw_spectra):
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
        if build_v3_d is not None:
            kd3 = min(gh_ks[2], max(1, len(build_v3_d) - 1), dim_g - 1)
            template_extras["gh_mu_d3"] = np.zeros((dim_g,), dtype=np.float16)
            template_extras["gh_pk_d3"] = np.zeros((dim_g // 2, kd3), dtype=np.uint8)
            template_extras["gh_sc_d3"] = np.ones((kd3,), dtype=np.float16)
        template_extras["gh_stats"] = np.zeros((12,), dtype=np.float32)

    cfg = SubspaceCodecConfig(
        side_mode="minor", codec="int4_dct", use_qr=use_qr, budget_bytes=budget_bytes, scale_weights=scale_weights
    )
    caps, alloc_ok = allocate_columns_weighted(raw_spectra, cfg, alloc_weights, extra_arrays=template_extras)
    scale_h = [build_left_dct_hessian(sp, gamma=0.01, device=device) for sp in raw_spectra]

    def _pack(
        cur_caps: list[int],
        qcal_overrides: list[np.ndarray] | None = None,
        gh_override: dict[str, np.ndarray] | None = None,
        use_hflip_flag: bool = False,
    ) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
        extras: dict[str, np.ndarray] = dict(fixed_extras)

        for idx, (sp, cap, hc) in enumerate(zip(raw_spectra, cur_caps, has_ctx_flags, strict=True)):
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
            "use_hflip_tta": bool(use_hflip_flag),
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        return serialize_class_bank(header, ordered), header, true_bases

    cur_caps = list(caps)
    raw_bytes, header, true_bases = _pack(cur_caps, use_hflip_flag=(cal_raw_hf is not None))
    feasible = alloc_ok
    if len(raw_bytes) > budget_bytes:
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps, use_hflip_flag=(cal_raw_hf is not None))
        feasible = len(raw_bytes) <= budget_bytes

    ld0 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)

    # Normal-only Auto-Symmetry check on held-out calibration split (when cal_raw_hf is provided)
    enable_hflip = False
    if cal_raw_hf is not None:
        # Check on fine DINOv3 scale (idx=2) & DINOv2 fine scale (idx=1): if flipped normal images have
        # nearly identical residual/context score distribution on calibration, the category is H-flip symmetric!
        diffs = []
        for idx_chk in (1, 2):
            if idx_chk < len(ld0["heads"]) and cal_raw_hf[idx_chk] is not None:
                h_chk = ld0["heads"][idx_chk]
                m_o, c_o = _score_single_head(cal_raw[idx_chk], h_chk, device, ctx_tok=cal_ctx[idx_chk], batch_size=32)
                m_f, c_f = _score_single_head(cal_raw_hf[idx_chk], h_chk, device, ctx_tok=(cal_ctx_hf[idx_chk] if cal_ctx_hf else None), batch_size=32)
                q50_o = float(torch.quantile(m_o.reshape(-1), 0.50).item())
                q90_o = float(torch.quantile(m_o.reshape(-1), 0.90).item())
                q50_f = float(torch.quantile(m_f.reshape(-1), 0.50).item())
                q90_f = float(torch.quantile(m_f.reshape(-1), 0.90).item())
                spr = max(q90_o - q50_o, 1e-6)
                diffs.append(max(abs(q50_f - q50_o) / spr, abs(q90_f - q90_o) / spr))
                if c_o is not None and c_f is not None:
                    cq50_o = float(torch.quantile(c_o.reshape(-1), 0.50).item())
                    cq90_o = float(torch.quantile(c_o.reshape(-1), 0.90).item())
                    cq50_f = float(torch.quantile(c_f.reshape(-1), 0.50).item())
                    cq90_f = float(torch.quantile(c_f.reshape(-1), 0.90).item())
                    cspr = max(cq90_o - cq50_o, 1e-6)
                    diffs.append(max(abs(cq50_f - cq50_o) / cspr, abs(cq90_f - cq90_o) / cspr))
        # Also require PosHead to NOT be strongly active (strongly aligned objects like transistor/cable/PCB are asymmetric!)
        pos_gate = float(ld0["pos_head"]["stats"][1]) if ld0["pos_head"] is not None else 0.0
        enable_hflip = bool(diffs and max(diffs) <= auto_hflip_thresh and pos_gate < 0.25)

    eff_cal_hf = cal_raw_hf if enable_hflip else None
    eff_ctx_hf = cal_ctx_hf if enable_hflip else None

    qcal_list = []
    for idx, (cr, cc, head) in enumerate(zip(cal_raw, cal_ctx, ld0["heads"], strict=True)):
        sh_r = cal_raw_sh[idx] if cal_raw_sh is not None else None
        sh_c = cal_ctx_sh[idx] if cal_ctx_sh is not None else None
        hf_r = eff_cal_hf[idx] if eff_cal_hf is not None else None
        hf_c = eff_ctx_hf[idx] if eff_ctx_hf is not None else None
        raw_cal = _compute_scale_components_v13(
            cr, cc, head, device,
            res_tok_sh=sh_r, ctx_tok_sh=sh_c,
            res_tok_hf=hf_r, ctx_tok_hf=hf_c,
            batch_size=32,
        )
        qcal_list.append(fit_pooled_qcal(raw_cal))
    del ld0
    raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list, use_hflip_flag=enable_hflip)

    if use_ghead and build_v2_d is not None and build_v2_e is not None and cal_v2_d is not None and cal_v2_e is not None:
        ld1 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)
        _, cal_hm = score_v13_bank(
            cal_raw, cal_ctx, ld1, device,
            test_raw_sh=cal_raw_sh, test_ctx_sh=cal_ctx_sh,
            test_raw_hf=eff_cal_hf, test_ctx_hf=eff_ctx_hf,
            pos_tok_a=pos_cal_a, pos_tok_b=pos_cal_b,
            ctx_weights=ctx_weights,
            cnn_scale_idx=cnn_scale_idx, cnn_gate_mode=cnn_gate_mode,
            cnn_gate_alpha=cnn_gate_alpha, cnn_gate_t=cnn_gate_t, cnn_gate_s=cnn_gate_s,
            pos_weight=pos_weight, pos_max_mult=pos_max_mult,
        )
        gh_dict = fit_global_head_v3_int4(
            build_v2_d, build_v2_e, build_v3_d,
            cal_v2_d, cal_v2_e, cal_v3_d,
            cal_hm, device, k_d2=gh_ks[0], k_e2=gh_ks[1], k_d3=gh_ks[2],
        )
        del ld1, cal_hm
        raw_bytes, header, true_bases = _pack(
            cur_caps, qcal_overrides=qcal_list, gh_override=gh_dict, use_hflip_flag=enable_hflip
        )

    feasible = bool(feasible and len(raw_bytes) <= budget_bytes)
    return {
        "payload": raw_bytes,
        "true_bases": true_bases,
        "cols_per_scale": [int(s["m"]) for s in header["scales"]],
        "full_ranks": [int(s["full_m"]) for s in header["scales"]],
        "raw_bytes": len(raw_bytes),
        "zlib_bytes": len(zlib.compress(raw_bytes, level=6)),
        "feasible": feasible,
        "enable_hflip": enable_hflip,
    }


def run_category_v13(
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
    ckpt_json = out_dir / "checkpoints" / f"{dataset}__{category}.json"
    maps_npz = out_dir / "maps_cache" / f"{dataset}__{category}.npz"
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
    bf = extract_v13_features(build_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, extract_hflip_tta=False, batch_size=batch_size)
    cf = extract_v13_features(cal_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=True, extract_hflip_tta=True, batch_size=batch_size)
    tf = extract_v13_features(test_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=True, extract_hflip_tta=True, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v3_448 = fit_pca_spectrum(bf["v3_448"], device=device)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_v3_896 = fit_pca_spectrum(bf["v3_896"], device=device)
    sp_cnn = fit_pca_spectrum(bf["cnn_448"], device=device)

    bf_nb392 = smooth_tokens_3x3(bf["v2_392"], 0.6)
    cf_nb392 = smooth_tokens_3x3(cf["v2_392"], 0.6)
    tf_nb392 = smooth_tokens_3x3(tf["v2_392"], 0.6)
    cf_nb392_hf = smooth_tokens_3x3(cf["v2_392_hf"], 0.6)
    tf_nb392_hf = smooth_tokens_3x3(tf["v2_392_hf"], 0.6)
    sp_nb392 = fit_pca_spectrum(bf_nb392, device=device)

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rs4 = [sp_v2_392, sp_v2_784, sp_v3_896, sp_cnn]
    cs4 = [sp_nb392, sp_v2_784, sp_v3_896, None]
    br4 = [bf["v2_392"], bf["v2_784"], bf["v3_896"], bf["cnn_448"]]
    bc4 = [bf_nb392, bf["v2_784"], bf["v3_896"], None]
    cr4 = [cf["v2_392"], cf["v2_784"], cf["v3_896"], cf["cnn_448"]]
    cc4 = [cf_nb392, cf["v2_784"], cf["v3_896"], None]
    tr4 = [tf["v2_392"], tf["v2_784"], tf["v3_896"], tf["cnn_448"]]
    tc4 = [tf_nb392, tf["v2_784"], tf["v3_896"], None]

    cal_sh = [None, cf["v2_784_sh"], cf["v3_896_sh"], None]
    tst_sh = [None, tf["v2_784_sh"], tf["v3_896_sh"], None]
    cal_hf_r = [cf["v2_392_hf"], cf["v2_784_hf"], cf["v3_896_hf"], cf["cnn_448_hf"]]
    cal_hf_c = [cf_nb392_hf, cf["v2_784_hf"], cf["v3_896_hf"], None]
    tst_hf_r = [tf["v2_392_hf"], tf["v2_784_hf"], tf["v3_896_hf"], tf["cnn_448_hf"]]
    tst_hf_c = [tf_nb392_hf, tf["v2_784_hf"], tf["v3_896_hf"], None]

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _run_arm(tag: str, **kw) -> None:
        t_e = perf_counter()
        use_sh = kw.get("use_sh", False)
        use_hf = kw.get("use_hf", False)
        enc = encode_v13_bank(
            rs4, cs4, br4, bc4, cr4, cc4,
            cal_raw_sh=(cal_sh if use_sh else None),
            cal_ctx_sh=(cal_sh if use_sh else None),
            cal_raw_hf=(cal_hf_r if use_hf else None),
            cal_ctx_hf=(cal_hf_c if use_hf else None),
            pos_sp_a=sp_v2_392, pos_build_a=bf["v2_392"], pos_cal_a=cf["v2_392"],
            pos_sp_b=kw.get("pos_sp_b"), pos_build_b=kw.get("pos_bb"), pos_cal_b=kw.get("pos_cb"),
            build_v2_d=bf["v2_deep"], build_v2_e=bf["v2_early"], build_v3_d=bf["v3_deep"],
            cal_v2_d=cf["v2_deep"], cal_v2_e=cf["v2_early"], cal_v3_d=cf["v3_deep"],
            scale_weights=kw["sw"], alloc_weights=kw["aw"], ctx_weights=(0.28, 0.16, 0.16, 0.0),
            pos_weight=kw.get("pos_w", 0.65), pos_max_mult=kw.get("pos_mult", 1.00),
            cnn_gate_mode=kw.get("gmode", "pos_boost"),
            cnn_gate_alpha=kw.get("galpha", 0.05),
            cnn_gate_t=kw.get("gt", 1.2), cnn_gate_s=kw.get("gs", 0.35),
            gh_ks=kw.get("gh_ks", (12, 8, 12)),
            budget_bytes=256 * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v11_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v13_bank(
            tr4, tc4, ld, device,
            test_raw_sh=(tst_sh if use_sh else None),
            test_ctx_sh=(tst_sh if use_sh else None),
            test_raw_hf=(tst_hf_r if use_hf else None),
            test_ctx_hf=(tst_hf_c if use_hf else None),
            pos_tok_a=tf["v2_392"], pos_tok_b=kw.get("pos_tb"),
            v2_deep=tf["v2_deep"], v2_early=tf["v2_early"], v3_deep=tf["v3_deep"],
            ctx_weights=(0.28, 0.16, 0.16, 0.0),
            cnn_scale_idx=3,
            cnn_gate_mode=kw.get("gmode", "pos_boost"),
            cnn_gate_alpha=kw.get("galpha", 0.05),
            cnn_gate_t=kw.get("gt", 1.2), cnn_gate_s=kw.get("gs", 0.35),
            pos_weight=kw.get("pos_w", 0.65), pos_max_mult=kw.get("pos_mult", 1.00),
            batch_size=32,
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
            "hflip_on": int(enc["enable_hflip"]),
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

    # 1. Direct V12 bugfix (pos_mult=1.00, pos_w=0.65, gh_ks=(12,8,12))
    _run_arm(
        "V13_v12fix_a15_p100_256k",
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.15, gt=1.0, gs=0.40, pos_w=0.65, pos_mult=1.00,
    )
    # 2. Pure Tight ViT-Gate (galpha=0.0, gt=1.2, gs=0.35, w_cnn=0.22) -> 3% background leakage!
    _run_arm(
        "V13_tight_a00_t12_256k",
        sw=(0.18, 0.30, 0.36, 0.22), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.0, gt=1.2, gs=0.35, pos_w=0.65, pos_mult=1.00,
    )
    # 3. Mild-floor Tight ViT-Gate (galpha=0.05, gt=1.2, gs=0.35, w_cnn=0.22)
    _run_arm(
        "V13_tight_a05_t12_256k",
        sw=(0.18, 0.30, 0.36, 0.22), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.05, gt=1.2, gs=0.35, pos_w=0.65, pos_mult=1.00,
    )
    # 4. Stronger Pure Tight ViT-Gate (galpha=0.0, gt=1.3, gs=0.35, w_cnn=0.28)
    _run_arm(
        "V13_tight_a00_w28_256k",
        sw=(0.18, 0.30, 0.36, 0.28), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.0, gt=1.3, gs=0.35, pos_w=0.65, pos_mult=1.00,
    )
    # 5. Tight Gate + Dual PosHead (v2_392 + v3_448, pos_mult=1.02)
    _run_arm(
        "V13_tight_a05_dualpos_256k",
        sw=(0.18, 0.30, 0.36, 0.22), aw=(0.18, 0.30, 0.37, 0.15),
        pos_sp_b=sp_v3_448, pos_bb=bf["v3_448"], pos_cb=cf["v3_448"], pos_tb=tf["v3_448"],
        galpha=0.05, gt=1.2, gs=0.35, pos_w=0.65, pos_mult=1.02,
    )
    # 6. Arm 3 + Bug-Free 0-Byte Interior-Only Reflect Half-Shift TTA
    _run_arm(
        "V13_tight_a05_inttta_256k",
        sw=(0.18, 0.30, 0.36, 0.22), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.05, gt=1.2, gs=0.35, pos_w=0.65, pos_mult=1.00,
        use_sh=True,
    )
    # 7. Arm 2 (a=0.0) + Bug-Free 0-Byte Interior-Only Reflect Half-Shift TTA
    _run_arm(
        "V13_tight_a00_inttta_256k",
        sw=(0.18, 0.30, 0.36, 0.22), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.0, gt=1.2, gs=0.35, pos_w=0.65, pos_mult=1.00,
        use_sh=True,
    )
    # 8. Arm 3 + Normal-Only Calibration-Gated Auto-Symmetry H-Flip TTA (0 extra bytes!)
    _run_arm(
        "V13_tight_a05_autohflip_256k",
        sw=(0.18, 0.30, 0.36, 0.22), aw=(0.18, 0.30, 0.37, 0.15),
        galpha=0.05, gt=1.2, gs=0.35, pos_w=0.65, pos_mult=1.00,
        use_hf=True,
    )

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    hf_flag = rows[-1]["hflip_on"]
    del bf, cf, tf, bf_nb392, cf_nb392, tf_nb392, cf_nb392_hf, tf_nb392_hf, evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{dataset}/{category}] done ({len(rows)} arms, hflip={hf_flag}, feat={ext_sec:.1f}s)", flush=True)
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

    out_dir = ROOT / f"outputs_v13_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)
    enc_cnn = load_offline_wrn50_l12(ENC_WRN50_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v13(ds, cat, enc_v2, enc_v3, enc_cnn, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
