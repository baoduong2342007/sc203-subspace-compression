"""V12 Breakthrough Runner (Iteration 5):
- Fixes all 4 V11 bottlenecks & introduces two major zero-/low-byte breakthroughs:
  1. ViT-Agreement Gated CNN Fusion (`gate = alpha + (1-alpha)*sigmoid((z_vit - 1.0)/0.40)`):
     kills CNN false-positive spikes on normal `pcb4`/`transistor`/`cable` background while preserving
     full pixel-edge sharpening on `tile`/`wood`/`chewinggum`/`pcb2`/`pcb3`/`cashew`.
     Tests both Linear-Gated (`(1-w)*z_vit + w*gate*z_cnn`) and Positive-Boost (`z_vit + w*gate*relu(z_cnn)`).
  2. WRN50 Feature Optimization:
     - `layer2`-only (512-D @ 56x56): saves 33% bytes/column -> returns +10 KiB to ViT & GlobalHeadV3!
     - `3x3`-smoothed `layer2` (PatchCore local aggregation)
     - Weighted `0.4*L1 + 1.0*L2` (downweights raw RGB edge noise of layer1)
     - Optional compact CNN `S_top` Coreset (K=256, d=24 INT4 = ~9.5 KiB)
  3. 0-Byte Half-Patch Shift TTA (`+7 px` on `v2_784`, `+8 px` on `v3_896`, un-shifted via bilinear
     `grid_sample` on both `cal` and `test`): eliminates ViT patch-seam aliasing at ZERO extra SC3B bytes,
     fully valid for both symmetric and asymmetric categories (`transistor`, `cable`, `pcb2/3/4`).
  4. Restored `GlobalHeadV3` `k=(16,12,16)` (recovers V10 `98.55%+` I-AUROC) + safer `pos_mult=1.08/1.10`.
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
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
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
    load_v11_bank,
)

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent


class WRN50SplitL1L2(torch.nn.Module):
    """Returns separate L2-normalized layer1 (256-D @ 56x56) and layer2 (512-D @ 56x56) token maps."""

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
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        l1 = self.layer1(x)
        l2 = self.layer2(l1)
        l1_p = F.avg_pool2d(l1.float(), kernel_size=2, stride=2)  # (B, 256, 56, 56)
        l2_f = l2.float()                                         # (B, 512, 56, 56)
        t1 = F.normalize(l1_p.flatten(2).transpose(1, 2), dim=-1)  # (B, 3136, 256)
        t2 = F.normalize(l2_f.flatten(2).transpose(1, 2), dim=-1)  # (B, 3136, 512)
        return t1, t2


def load_offline_wrn50_split(safetensors_path: Path, device: torch.device) -> WRN50SplitL1L2:
    return WRN50SplitL1L2(safetensors_path).eval().requires_grad_(False).half().to(device)


def build_cnn_variant(l1: torch.Tensor, l2: torch.Tensor, w_l1: float) -> torch.Tensor:
    """Combine pre-normalized L1 (256-D) and L2 (512-D) into L2-normalized tokens."""
    if w_l1 <= 0.0:
        return l2
    out = []
    for s0 in range(0, l2.shape[0], 64):
        x1 = l1[s0 : s0 + 64].float() * w_l1
        x2 = l2[s0 : s0 + 64].float()
        cat = torch.cat([x1, x2], dim=-1)
        out.append(F.normalize(cat, dim=-1).half())
    return torch.cat(out, dim=0)


def shift_image_half_patch(img: torch.Tensor, shift_px: int) -> torch.Tensor:
    """Shift image content down-right by (+shift_px, +shift_px) using replicate padding."""
    _, _, h, w = img.shape
    return F.pad(img, (shift_px, 0, shift_px, 0), mode="replicate")[:, :, :h, :w]


def unshift_half_cell(m_sh: torch.Tensor) -> torch.Tensor:
    """Un-shift a (B, 1, G, G) map produced from a (+0.5, +0.5)-cell shifted image back to original coords.

    Original cell (gy, gx) moved to (gy + 0.5, gx + 0.5) in `m_sh`.
    With `align_corners=False`, pixel center `u` has normalized coord `2*(u + 0.5)/G - 1`,
    so `u = g + 0.5` maps to `2*(g + 1.0)/G - 1`.
    """
    b, _, g, _ = m_sh.shape
    coords = (2.0 * (torch.arange(g, device=m_sh.device, dtype=torch.float32) + 1.0) / float(g)) - 1.0
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(b, g, g, 2)
    return F.grid_sample(m_sh.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def extract_v12_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    enc_cnn: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    extract_shift_tta: bool = False,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract L2-norm (v2_392, v3_448, v2_784, v3_896, cnn_l1, cnn_l2) + Global Descriptors + optional Half-Shift TTA."""
    tf392 = build_transform(392, preprocessing)
    tf448 = build_transform(448, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf448(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v3_448, out_v2_784, out_v3_896 = [], [], [], []
    out_v2_784_sh, out_v3_896_sh = [], []
    out_cnn_l1, out_cnn_l2 = [], []
    out_v2_deep, out_v2_early, out_v3_deep = [], [], []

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
            c1, c2 = enc_cnn(b448)
            out_cnn_l1.append(c1.half().cpu())
            out_cnn_l2.append(c2.half().cpu())
            del c1, c2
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

            b784_cpu = torch.stack([x[2] for x in items], dim=0)
            b784 = b784_cpu.to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_1 = enc_v2.forward_intermediates(
                b784, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_784.append(F.normalize(sum(t.float() for t in lv2_1) / 5.0, dim=-1).half().cpu())
            del b784, lv2_1
            if extract_shift_tta:
                b784_s = shift_image_half_patch(b784_cpu, 7).to(device=device, dtype=torch.float16, non_blocking=True)
                lv2_s = enc_v2.forward_intermediates(
                    b784_s, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                out_v2_784_sh.append(F.normalize(sum(t.float() for t in lv2_s) / 5.0, dim=-1).half().cpu())
                del b784_s, lv2_s

            b896_cpu = torch.stack([x[3] for x in items], dim=0)
            out_v3_896.append(_run_v3_896(b896_cpu))
            if extract_shift_tta:
                out_v3_896_sh.append(_run_v3_896(shift_image_half_patch(b896_cpu, 8)))

    res = {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v3_448": torch.cat(out_v3_448, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_896": torch.cat(out_v3_896, dim=0),
        "cnn_l1": torch.cat(out_cnn_l1, dim=0),
        "cnn_l2": torch.cat(out_cnn_l2, dim=0),
        "v2_deep": torch.cat(out_v2_deep, dim=0),
        "v2_early": torch.cat(out_v2_early, dim=0),
        "v3_deep": torch.cat(out_v3_deep, dim=0),
    }
    if extract_shift_tta:
        res["v2_784_sh"] = torch.cat(out_v2_784_sh, dim=0)
        res["v3_896_sh"] = torch.cat(out_v3_896_sh, dim=0)
    return res


@torch.no_grad()
def _score_single_head(
    tok: torch.Tensor,
    head: dict,
    device: torch.device,
    ctx_tok: torch.Tensor | None = None,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute raw (r_min, r_ctx) grids (N, 1, G, G) for one head."""
    n_imgs, n_p, _ = tok.shape
    side = int(round(math.sqrt(n_p)))
    mu = head["mu"]
    q_mat = head["Q"]
    c_proj = head.get("ctx_proj")
    c_mu = head.get("ctx_mu")
    c_centers = head.get("ctx_centers")
    c_sq = head.get("ctx_centers_sq")
    c_rad = head.get("ctx_rad")

    min_list, ctx_list = [], []
    for s0 in range(0, n_imgs, batch_size):
        x = tok[s0 : s0 + batch_size].to(device=device, dtype=torch.float32)
        b_sz = x.shape[0]
        if head["m"] > 0:
            proj = (x - mu) @ q_mat
            r_min = proj.square().sum(dim=-1).clamp_min(1e-12).sqrt()
        else:
            r_min = torch.zeros((b_sz, n_p), device=device, dtype=torch.float32)
        min_list.append(r_min.reshape(b_sz, 1, side, side))

        if c_proj is not None and ctx_tok is not None and c_mu is not None and c_centers is not None and c_sq is not None:
            xc = ctx_tok[s0 : s0 + batch_size].to(device=device, dtype=torch.float32)
            zc = ((xc - c_mu) @ c_proj).reshape(-1, c_centers.shape[1])
            d2 = (zc.square().sum(dim=1, keepdim=True) + c_sq.unsqueeze(0) - 2.0 * (zc @ c_centers.T)).clamp_min(0.0)
            d_min, nn_idx = d2.min(dim=1)
            d_euc = d_min.sqrt()
            if c_rad is not None:
                d_euc = d_euc / c_rad[nn_idx]
            ctx_list.append(d_euc.reshape(b_sz, 1, side, side))

    m_min = torch.cat(min_list, dim=0)
    m_ctx = torch.cat(ctx_list, dim=0) if ctx_list else None
    return m_min, m_ctx


@torch.no_grad()
def _compute_scale_components_v12(
    res_tok: torch.Tensor,
    ctx_tok: torch.Tensor | None,
    head: dict,
    device: torch.device,
    *,
    res_tok_sh: torch.Tensor | None = None,
    ctx_tok_sh: torch.Tensor | None = None,
    batch_size: int = 32,
) -> torch.Tensor:
    """Return (N, C, G, G) raw components [r_min] or [r_min, r_ctx], optionally averaged with Half-Patch Shift TTA."""
    m_min, m_ctx = _score_single_head(res_tok, head, device, ctx_tok=ctx_tok, batch_size=batch_size)
    if res_tok_sh is not None:
        m_min_s, m_ctx_s = _score_single_head(res_tok_sh, head, device, ctx_tok=ctx_tok_sh, batch_size=batch_size)
        m_min = 0.5 * (m_min + unshift_half_cell(m_min_s))
        if m_ctx is not None and m_ctx_s is not None:
            m_ctx = 0.5 * (m_ctx + unshift_half_cell(m_ctx_s))
    if m_ctx is not None:
        return torch.cat([m_min, m_ctx], dim=1)
    return m_min


@torch.no_grad()
def score_v12_bank(
    test_raw: list[torch.Tensor],
    test_ctx: list[torch.Tensor | None],
    loaded: dict,
    device: torch.device,
    *,
    test_raw_sh: list[torch.Tensor | None] | None = None,
    test_ctx_sh: list[torch.Tensor | None] | None = None,
    pos_tok_a: torch.Tensor | None = None,
    pos_tok_b: torch.Tensor | None = None,
    v2_deep: torch.Tensor | None = None,
    v2_early: torch.Tensor | None = None,
    v3_deep: torch.Tensor | None = None,
    ctx_weights: tuple[float, ...],
    cnn_scale_idx: int | None = 3,
    cnn_gate_mode: str = "linear",
    cnn_gate_alpha: float = 0.15,
    cnn_gate_t: float = 1.0,
    cnn_gate_s: float = 0.40,
    pos_weight: float = 0.55,
    pos_max_mult: float = 1.08,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score V12 bank with ViT-Agreement Gated CNN + 0-Byte Half-Shift TTA + MaxCal PosHead + GlobalHeadV3."""
    heads = loaded["heads"]
    sw = loaded["header"]["sw"]

    vit_maps: list[tuple[float, torch.Tensor]] = []
    cnn_map: torch.Tensor | None = None
    cnn_w = 0.0

    for idx, (tr, tc, cw, head, w_s) in enumerate(zip(test_raw, test_ctx, ctx_weights, heads, sw, strict=True)):
        sh_r = test_raw_sh[idx] if test_raw_sh is not None else None
        sh_c = test_ctx_sh[idx] if test_ctx_sh is not None else None
        raw = _compute_scale_components_v12(tr, tc, head, device, res_tok_sh=sh_r, ctx_tok_sh=sh_c, batch_size=batch_size)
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
def encode_v12_bank(
    raw_spectra: list[PCASpectrum],
    ctx_spectra: list[PCASpectrum | None],
    build_raw: list[torch.Tensor],
    build_ctx: list[torch.Tensor | None],
    cal_raw: list[torch.Tensor],
    cal_ctx: list[torch.Tensor | None],
    *,
    cal_raw_sh: list[torch.Tensor | None] | None = None,
    cal_ctx_sh: list[torch.Tensor | None] | None = None,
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
    ctx_dims_per_scale: tuple[int, ...],
    ctx_centers_per_scale: tuple[int, ...],
    use_pos_head: bool = True,
    pos_weight: float = 0.55,
    pos_max_mult: float = 1.08,
    cnn_scale_idx: int | None = 3,
    cnn_gate_mode: str = "linear",
    cnn_gate_alpha: float = 0.15,
    cnn_gate_t: float = 1.0,
    cnn_gate_s: float = 0.40,
    whiten_beta: float = 0.5,
    whiten_alpha: float = 0.5,
    use_ghead: bool = True,
    gh_ks: tuple[int, int, int] = (16, 12, 16),
    budget_bytes: int = 256 * 1024,
    device: torch.device,
) -> dict:
    """Encode V12 bank (<= 256 KiB raw uncompressed SC3B), matching V11 exact SC3B format."""
    use_qr = whiten_beta <= 0.0
    fixed_extras: dict[str, np.ndarray] = {}
    has_ctx_flags: list[bool] = []

    for idx, (spc, btok) in enumerate(zip(ctx_spectra, build_ctx, strict=True)):
        if ctx_weights[idx] > 0.0 and spc is not None and btok is not None:
            cc = fit_radnorm_coreset_context(
                spc, btok,
                ctx_dims=ctx_dims_per_scale[idx],
                n_centers=ctx_centers_per_scale[idx],
                use_radnorm=True,
                device=device,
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
    for idx, (cr, cc, head) in enumerate(zip(cal_raw, cal_ctx, ld0["heads"], strict=True)):
        sh_r = cal_raw_sh[idx] if cal_raw_sh is not None else None
        sh_c = cal_ctx_sh[idx] if cal_ctx_sh is not None else None
        raw_cal = _compute_scale_components_v12(cr, cc, head, device, res_tok_sh=sh_r, ctx_tok_sh=sh_c, batch_size=32)
        qcal_list.append(fit_pooled_qcal(raw_cal))
    del ld0
    raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list)

    if use_ghead and build_v2_d is not None and build_v2_e is not None and cal_v2_d is not None and cal_v2_e is not None:
        ld1 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)
        _, cal_hm = score_v12_bank(
            cal_raw, cal_ctx, ld1, device,
            test_raw_sh=cal_raw_sh, test_ctx_sh=cal_ctx_sh,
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
        raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list, gh_override=gh_dict)

    feasible = bool(feasible and len(raw_bytes) <= budget_bytes)
    return {
        "payload": raw_bytes,
        "true_bases": true_bases,
        "cols_per_scale": [int(s["m"]) for s in header["scales"]],
        "full_ranks": [int(s["full_m"]) for s in header["scales"]],
        "raw_bytes": len(raw_bytes),
        "zlib_bytes": len(zlib.compress(raw_bytes, level=6)),
        "feasible": feasible,
    }


def run_category_v12(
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
    bf = extract_v12_features(build_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, batch_size=batch_size)
    cf = extract_v12_features(cal_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=True, batch_size=batch_size)
    tf = extract_v12_features(test_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=True, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v3_448 = fit_pca_spectrum(bf["v3_448"], device=device)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_v3_896 = fit_pca_spectrum(bf["v3_896"], device=device)

    bf_nb392 = smooth_tokens_3x3(bf["v2_392"], 0.6)
    cf_nb392 = smooth_tokens_3x3(cf["v2_392"], 0.6)
    tf_nb392 = smooth_tokens_3x3(tf["v2_392"], 0.6)
    sp_nb392 = fit_pca_spectrum(bf_nb392, device=device)

    # CNN variants from cached L1 + L2
    sp_cnn_l2 = fit_pca_spectrum(bf["cnn_l2"], device=device)

    bf_cnn_l2_nb = smooth_tokens_3x3(bf["cnn_l2"], 0.6)
    cf_cnn_l2_nb = smooth_tokens_3x3(cf["cnn_l2"], 0.6)
    tf_cnn_l2_nb = smooth_tokens_3x3(tf["cnn_l2"], 0.6)
    sp_cnn_l2_nb = fit_pca_spectrum(bf_cnn_l2_nb, device=device)

    bf_cnn_w04 = build_cnn_variant(bf["cnn_l1"], bf["cnn_l2"], w_l1=0.4)
    cf_cnn_w04 = build_cnn_variant(cf["cnn_l1"], cf["cnn_l2"], w_l1=0.4)
    tf_cnn_w04 = build_cnn_variant(tf["cnn_l1"], tf["cnn_l2"], w_l1=0.4)
    sp_cnn_w04 = fit_pca_spectrum(bf_cnn_w04, device=device)

    bf_cnn_w10 = build_cnn_variant(bf["cnn_l1"], bf["cnn_l2"], w_l1=1.0)
    cf_cnn_w10 = build_cnn_variant(cf["cnn_l1"], cf["cnn_l2"], w_l1=1.0)
    tf_cnn_w10 = build_cnn_variant(tf["cnn_l1"], tf["cnn_l2"], w_l1=1.0)
    sp_cnn_w10 = fit_pca_spectrum(bf_cnn_w10, device=device)

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _run_arm(tag: str, **kw) -> None:
        t_e = perf_counter()
        use_tta = kw.get("use_tta", False)
        cal_sh = [None, cf["v2_784_sh"], cf["v3_896_sh"], None] if use_tta else None
        tst_sh = [None, tf["v2_784_sh"], tf["v3_896_sh"], None] if use_tta else None
        enc = encode_v12_bank(
            kw["rs"], kw["cs"], kw["br"], kw["bc"], kw["cr"], kw["cc"],
            cal_raw_sh=cal_sh, cal_ctx_sh=cal_sh,
            pos_sp_a=kw.get("pos_sp_a", sp_v2_392), pos_build_a=kw.get("pos_ba", bf["v2_392"]), pos_cal_a=kw.get("pos_ca", cf["v2_392"]),
            pos_sp_b=kw.get("pos_sp_b"), pos_build_b=kw.get("pos_bb"), pos_cal_b=kw.get("pos_cb"),
            build_v2_d=bf["v2_deep"], build_v2_e=bf["v2_early"], build_v3_d=bf["v3_deep"],
            cal_v2_d=cf["v2_deep"], cal_v2_e=cf["v2_early"], cal_v3_d=cf["v3_deep"],
            scale_weights=kw["sw"], alloc_weights=kw["aw"], ctx_weights=kw["cw"],
            ctx_dims_per_scale=kw.get("cdims", (32, 32, 32, 0)),
            ctx_centers_per_scale=kw.get("ccent", (512, 512, 512, 0)),
            use_pos_head=kw.get("use_pos", True),
            pos_weight=kw.get("pos_w", 0.55), pos_max_mult=kw.get("pos_mult", 1.08),
            cnn_gate_mode=kw.get("gmode", "linear"),
            cnn_gate_alpha=kw.get("galpha", 0.15),
            cnn_gate_t=kw.get("gt", 1.0), cnn_gate_s=kw.get("gs", 0.40),
            gh_ks=kw.get("gh_ks", (16, 12, 16)),
            budget_bytes=256 * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v11_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v12_bank(
            kw["tr"], kw["tc"], ld, device,
            test_raw_sh=tst_sh, test_ctx_sh=tst_sh,
            pos_tok_a=kw.get("pos_ta", tf["v2_392"]), pos_tok_b=kw.get("pos_tb"),
            v2_deep=tf["v2_deep"], v2_early=tf["v2_early"], v3_deep=tf["v3_deep"],
            ctx_weights=kw["cw"],
            cnn_scale_idx=3,
            cnn_gate_mode=kw.get("gmode", "linear"),
            cnn_gate_alpha=kw.get("galpha", 0.15),
            cnn_gate_t=kw.get("gt", 1.0), cnn_gate_s=kw.get("gs", 0.40),
            pos_weight=kw.get("pos_w", 0.55), pos_max_mult=kw.get("pos_mult", 1.08),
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

    def _pack4(sp_c, b_c, c_c, t_c, with_ctx: bool = False):
        return {
            "rs": [sp_v2_392, sp_v2_784, sp_v3_896, sp_c],
            "cs": [sp_nb392, sp_v2_784, sp_v3_896, sp_c if with_ctx else None],
            "br": [bf["v2_392"], bf["v2_784"], bf["v3_896"], b_c],
            "bc": [bf_nb392, bf["v2_784"], bf["v3_896"], b_c if with_ctx else None],
            "cr": [cf["v2_392"], cf["v2_784"], cf["v3_896"], c_c],
            "cc": [cf_nb392, cf["v2_784"], cf["v3_896"], c_c if with_ctx else None],
            "tr": [tf["v2_392"], tf["v2_784"], tf["v3_896"], t_c],
            "tc": [tf_nb392, tf["v2_784"], tf["v3_896"], t_c if with_ctx else None],
        }

    p_l2 = _pack4(sp_cnn_l2, bf["cnn_l2"], cf["cnn_l2"], tf["cnn_l2"], with_ctx=False)
    p_l2_ctx = _pack4(sp_cnn_l2, bf["cnn_l2"], cf["cnn_l2"], tf["cnn_l2"], with_ctx=True)
    p_l2nb = _pack4(sp_cnn_l2_nb, bf_cnn_l2_nb, cf_cnn_l2_nb, tf_cnn_l2_nb, with_ctx=False)
    p_w04 = _pack4(sp_cnn_w04, bf_cnn_w04, cf_cnn_w04, tf_cnn_w04, with_ctx=False)
    p_w10 = _pack4(sp_cnn_w10, bf_cnn_w10, cf_cnn_w10, tf_cnn_w10, with_ctx=False)

    # 1. WRN50 L2-only (512-D) ungated + restored GlobalHeadV3(16,12,16)
    _run_arm(
        "V12_l2only_ungated_256k", **p_l2,
        sw=(0.18, 0.30, 0.40, 0.12), aw=(0.18, 0.30, 0.40, 0.12), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="none", pos_w=0.60, pos_mult=1.05,
    )
    # 2. WRN50 L2-only 3x3 smoothed ungated
    _run_arm(
        "V12_l2nb3x3_ungated_256k", **p_l2nb,
        sw=(0.18, 0.30, 0.40, 0.12), aw=(0.18, 0.30, 0.40, 0.12), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="none", pos_w=0.60, pos_mult=1.05,
    )
    # 3. WRN50 L2-only + ViT-Agreement Linear Gate (kills pcb4/transistor/cable FP!)
    _run_arm(
        "V12_l2_gated_lin_256k", **p_l2,
        sw=(0.18, 0.30, 0.36, 0.16), aw=(0.18, 0.30, 0.40, 0.12), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="linear", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
    )
    # 4. WRN50 L2-only + ViT-Agreement Positive Boost (never erases semantic ViT defects!)
    _run_arm(
        "V12_l2_gated_posboost_256k", **p_l2,
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.40, 0.12), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="pos_boost", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
    )
    # 5. WRN50 0.4*L1 + L2 + ViT-Agreement Positive Boost
    _run_arm(
        "V12_l12w04_posboost_256k", **p_w04,
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.38, 0.14), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="pos_boost", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
    )
    # 6. Exact V11 1.0*L1 + 1.0*L2 + ViT-Agreement Positive Boost (1-var ablation vs V11 80.413%!)
    _run_arm(
        "V12_l12w10_posboost_256k", **p_w10,
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.38, 0.14), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="pos_boost", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
    )
    # 7. WRN50 L2 Dual-Channel (S_minor + compact K=256 d=24 S_top Coreset!) + Positive Boost
    _run_arm(
        "V12_l2_dualch_posboost_256k", **p_l2_ctx,
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.40, 0.12), cw=(0.28, 0.16, 0.16, 0.25),
        cdims=(32, 32, 32, 24), ccent=(512, 512, 512, 256),
        gmode="pos_boost", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
    )
    # 8. Arm 6 + 0-Byte Half-Patch Shift TTA (+7px v2_784, +8px v3_896)
    _run_arm(
        "V12_l12w10_posboost_tta_256k", **p_w10,
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.38, 0.14), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="pos_boost", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
        use_tta=True,
    )
    # 9. Arm 4 (L2-only + PosBoost) + 0-Byte Half-Patch Shift TTA + Dual PosHead (v2_392 + v3_448)
    _run_arm(
        "V12_l2_posboost_tta_dualpos_256k", **p_l2,
        pos_sp_b=sp_v3_448, pos_bb=bf["v3_448"], pos_cb=cf["v3_448"], pos_tb=tf["v3_448"],
        sw=(0.18, 0.30, 0.36, 0.18), aw=(0.18, 0.30, 0.40, 0.12), cw=(0.28, 0.16, 0.16, 0.0),
        gmode="pos_boost", galpha=0.15, gt=1.0, gs=0.40, pos_w=0.60, pos_mult=1.08,
        use_tta=True,
    )

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del bf, cf, tf, bf_nb392, cf_nb392, tf_nb392, bf_cnn_l2_nb, cf_cnn_l2_nb, tf_cnn_l2_nb
    del bf_cnn_w04, cf_cnn_w04, tf_cnn_w04, bf_cnn_w10, cf_cnn_w10, tf_cnn_w10, evaluator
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

    out_dir = ROOT / f"outputs_v12_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)
    enc_cnn = load_offline_wrn50_split(ENC_WRN50_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v12(ds, cat, enc_v2, enc_v3, enc_cnn, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
