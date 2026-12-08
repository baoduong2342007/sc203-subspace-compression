"""V14 Breakthrough Runner (Iteration 7):
Addresses the final 2 bottlenecks found in V13 while pushing the monotonic Tight ViT-Gated CNN curve to its optimum:
  1. 0-Byte Normal-Only Heavy-Tail Calibration (`spread = max(q90 - q50, (q99.5 - q50) / tail_div)` on held-out `calibration`):
     automatically crushes heavy-tailed metallic/solder CNN spikes on `pcb4`/`cable`/`transistor` by 2-3x
     while leaving thin-tailed texture manifolds (`tile`, `wood`, `chewinggum`, `cashew`) 100% untouched!
     Stored inside the existing `qcal_idx` fp16 array -> ZERO extra SC3B bytes!
  2. Higher Tight-Gated CNN Boost (`w_cnn = 0.28 / 0.38 / 0.48`, `galpha=0.0`, `gt=1.3..1.6`):
     safely unlocks stronger CNN edge sharpening on `tile`/`wood`/`pcb2`/`pcb3`/`chewinggum`/`cashew` once specular spikes are tail-calibrated.
  3. Lean CNN Budget (`aw = (0.18, 0.32, 0.42, 0.08)`): returns ~10 KiB (~25 extra minor columns!) to DINOv2_784 & DINOv3_896.
  4. Smooth Spike Cap (`c * tanh(relu(z_cnn) / c)`): bounds extreme CNN outlier spikes cleanly.
  5. 0-Byte Calibration-Gated Auto-Symmetry H-Flip TTA (proven zero-regression free gain in V13!).
Strictly normal-only (`build` + `calibration`), raw uncompressed SC3B <= 256 KiB (also supports 128 KiB / 64 KiB for Dev-27!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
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
)
from run_v13_breakthrough import (
    _compute_scale_components_v13,
    extract_v13_features,
)

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def fit_tail_aware_qcal(raw_cal: torch.Tensor, tail_div: float = 0.0) -> np.ndarray:
    """Pooled (q50, spread) calibration on held-out normal split; if tail_div > 0, protects against heavy-tail normal spikes:
    spread = max(q90 - q50, (q99.5 - q50) / tail_div).
    Returns fp16 array of shape (2, C).
    """
    c_dim = int(raw_cal.shape[1])
    out = np.zeros((2, c_dim), dtype=np.float32)
    for c in range(c_dim):
        v = raw_cal[:, c].reshape(-1).float()
        if v.numel() > 2_000_000:
            step = max(1, v.numel() // 2_000_000)
            v = v[::step]
        q50 = float(torch.quantile(v, 0.50).item())
        q90 = float(torch.quantile(v, 0.90).item())
        spr = max(q90 - q50, 1e-4)
        if tail_div > 0.0:
            q995 = float(torch.quantile(v, 0.995).item())
            spr = max(spr, (q995 - q50) / tail_div)
        out[0, c] = q50
        out[1, c] = max(spr, 1e-4)
    return out.astype(np.float16)


SCORE_KEYS = (
    "ctx_weights", "cnn_scale_idx", "cnn_gate_mode", "cnn_gate_alpha", "cnn_gate_t", "cnn_gate_s",
    "cnn_softcap", "pos_weight", "pos_max_mult",
)


def resolve_score_cfg(header: dict, overrides: dict) -> dict:
    unknown = set(overrides) - set(SCORE_KEYS)
    if unknown:
        raise TypeError(f"Unknown scoring settings: {sorted(unknown)}")
    given = {k: (list(v) if isinstance(v, tuple) else v) for k, v in overrides.items()}
    stored = header.get("score_cfg")
    if stored is None:
        missing = set(SCORE_KEYS) - set(given)
        if missing:
            raise ValueError(f"Bank header has no score_cfg; pass {sorted(missing)}")
        return given
    cfg = dict(zip(SCORE_KEYS, stored, strict=True))
    wrong = {k: (v, cfg[k]) for k, v in given.items() if v != cfg[k]}
    if wrong:
        raise ValueError(f"Scoring settings differ from the bank header (given, stored): {wrong}")
    return cfg


@torch.no_grad()
def score_v14_bank(
    test_raw: list[torch.Tensor],
    test_ctx: list[torch.Tensor | None],
    loaded: dict,
    device: torch.device,
    *,
    test_raw_hf: list[torch.Tensor | None] | None = None,
    test_ctx_hf: list[torch.Tensor | None] | None = None,
    pos_tok_a: torch.Tensor | None = None,
    pos_tok_b: torch.Tensor | None = None,
    v2_deep: torch.Tensor | None = None,
    v2_early: torch.Tensor | None = None,
    v3_deep: torch.Tensor | None = None,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    **overrides,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score with the settings stored in the bank header; an override that disagrees with them is an error.

    Banks written before score_cfg existed carry no settings, so there every key of SCORE_KEYS must be passed.
    """
    heads = loaded["heads"]
    sw = loaded["header"]["sw"]
    cfg = resolve_score_cfg(loaded["header"], overrides)
    ctx_weights = cfg["ctx_weights"]
    cnn_scale_idx, cnn_gate_mode = cfg["cnn_scale_idx"], cfg["cnn_gate_mode"]
    cnn_gate_alpha, cnn_gate_t, cnn_gate_s = cfg["cnn_gate_alpha"], cfg["cnn_gate_t"], cfg["cnn_gate_s"]
    cnn_softcap, pos_weight, pos_max_mult = cfg["cnn_softcap"], cfg["pos_weight"], cfg["pos_max_mult"]
    use_hf = bool(loaded["header"].get("use_hflip_tta", False))
    if use_hf:
        if test_raw_hf is None or len(test_raw_hf) != len(heads) or any(x is None for x in test_raw_hf):
            raise ValueError("Bank was calibrated with H-flip averaging: flipped test features are required")
        for idx, (cw, head) in enumerate(zip(ctx_weights, heads, strict=True)):
            if cw > 0.0 and head["ctx_proj"] is not None:
                if test_ctx_hf is None or len(test_ctx_hf) != len(heads) or test_ctx_hf[idx] is None:
                    raise ValueError(
                        f"Bank was calibrated with H-flip averaging: flipped context features are required for scale {idx}"
                    )

    vit_maps: list[tuple[float, torch.Tensor]] = []
    cnn_map: torch.Tensor | None = None
    cnn_w = 0.0

    for idx, (tr, tc, cw, head, w_s) in enumerate(zip(test_raw, test_ctx, ctx_weights, heads, sw, strict=True)):
        hf_r = test_raw_hf[idx] if (use_hf and test_raw_hf is not None) else None
        hf_c = test_ctx_hf[idx] if (use_hf and test_ctx_hf is not None) else None
        raw = _compute_scale_components_v13(
            tr, tc, head, device, res_tok_hf=hf_r, ctx_tok_hf=hf_c, batch_size=batch_size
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
        c_pos = cnn_map.clamp_min(0.0)
        if cnn_softcap > 0.0:
            c_pos = cnn_softcap * torch.tanh(c_pos / cnn_softcap)
        if cnn_gate_mode == "none":
            heatmap = (1.0 - cnn_w) * z_vit + cnn_w * cnn_map
        elif cnn_gate_mode == "pos_boost":
            gate = cnn_gate_alpha + (1.0 - cnn_gate_alpha) * torch.sigmoid((z_vit - cnn_gate_t) / cnn_gate_s)
            heatmap = z_vit + cnn_w * gate * c_pos
        else:
            raise ValueError(f"Unknown cnn_gate_mode: {cnn_gate_mode}")
    else:
        heatmap = z_vit

    ph = loaded["pos_head"]
    if ph is not None and pos_weight > 0.0:
        _, gate_pos, rad_f, is_dual_f = (float(v) for v in ph["stats"])
        is_dual = is_dual_f > 0.5
        if gate_pos > 1e-4:
            if pos_tok_a is None:
                raise ValueError("Bank has an active positional head: pos_tok_a is required")
            if is_dual and "proj_b" in ph and pos_tok_b is None:
                raise ValueError("Bank has an active dual positional head: pos_tok_b is required")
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
    if gh is not None and v2_deep is not None:
        m50, miqr, d2_50, d2_iqr, e2_50, e2_iqr, d3_50, d3_iqr, wd2, we2, wd3, hinge = (float(v) for v in gh["stats"])

        def _res(x, mu_g, proj_g):
            d = x.to(device=device, dtype=torch.float32) - mu_g
            p = d @ proj_g
            return (d.square().sum(dim=1) - p.square().sum(dim=1)).clamp_min(0.0).sqrt()

        zm = (multi_quantile_map_score(heatmap) - m50) / miqr
        zd2 = (_res(v2_deep, gh["mu_d2"], gh["proj_d2"]) - d2_50) / d2_iqr
        score = zm + wd2 * F.softplus(zd2 - hinge)
        if "mu_e2" in gh and v2_early is not None and we2 > 0.0:
            ze2 = (_res(v2_early, gh["mu_e2"], gh["proj_e2"]) - e2_50) / e2_iqr
            score = score + we2 * F.softplus(ze2 - hinge)
        if "mu_d3" in gh and v3_deep is not None and wd3 > 0.0:
            zd3 = (_res(v3_deep, gh["mu_d3"], gh["proj_d3"]) - d3_50) / d3_iqr
            score = score + wd3 * F.softplus(zd3 - hinge)
    else:
        score = multi_quantile_map_score(heatmap)

    return score, heatmap


@torch.no_grad()
def encode_v14_bank(
    raw_spectra: list[PCASpectrum],
    ctx_spectra: list[PCASpectrum | None],
    build_raw: list[torch.Tensor],
    build_ctx: list[torch.Tensor | None],
    cal_raw: list[torch.Tensor],
    cal_ctx: list[torch.Tensor | None],
    *,
    cal_raw_hf: list[torch.Tensor | None] | None = None,
    cal_ctx_hf: list[torch.Tensor | None] | None = None,
    auto_hflip_thresh: float = 0.14,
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
    tail_div_per_scale: tuple[float, ...] = (0.0, 0.0, 0.0, 2.5),
    ctx_dims: int = 32,
    n_centers: int = 512,
    use_pos_head: bool = True,
    pos_weight: float = 0.65,
    pos_max_mult: float = 1.00,
    cnn_scale_idx: int | None = 3,
    cnn_gate_mode: str = "pos_boost",
    cnn_gate_alpha: float = 0.0,
    cnn_gate_t: float = 1.3,
    cnn_gate_s: float = 0.35,
    cnn_softcap: float = 0.0,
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
            if spc is raw_spectra[idx]:
                cc.pop("ctx_mu", None)
            for k, v in cc.items():
                fixed_extras[f"{k}_{idx}"] = v
            has_ctx_flags.append(True)
        else:
            has_ctx_flags.append(False)

    # Always compute geometric pos_gate when pos inputs are given (0 bytes in bank if pos_head is disabled/inactive),
    # so Auto-HFlip never falsely activates on aligned classes at low budgets (e.g. 64 KiB) when pos_head is omitted.
    pos_gate_hflip = 0.0
    if pos_sp_a is not None and pos_build_a is not None and pos_cal_a is not None:
        ph = fit_maxcal_pos_head(
            pos_sp_a, pos_build_a, pos_cal_a,
            sp_b=pos_sp_b, build_b=pos_build_b, cal_b=pos_cal_b,
            device=device,
        )
        r2_shift = float(ph["pos_stats"][0])
        pos_gate_hflip = max(0.0, min(1.0, (r2_shift - 0.50) / 0.30))
        if use_pos_head and float(ph["pos_stats"][1]) > 1e-4:
            if pos_sp_a is raw_spectra[0]:
                ph.pop("pos_mu_a", None)
            fixed_extras.update(ph)

    template_extras: dict[str, np.ndarray] = dict(fixed_extras)
    if whiten_beta > 0.0:
        # Reserve compact placeholder; exact budget shrink/top-up below utilizes actual packed col_w size.
        for idx, sp in enumerate(raw_spectra):
            template_extras[f"col_w_{idx}"] = np.ones((min(sp.k_minor, 32),), dtype=np.float16)
    for idx, hc in enumerate(has_ctx_flags):
        template_extras[f"qcal_{idx}"] = np.ones((2, 2 if hc else 1), dtype=np.float16)

    if use_ghead and build_v2_d is not None:
        dim_g = int(build_v2_d.shape[1])
        kd2 = min(gh_ks[0], max(1, len(build_v2_d) - 1), dim_g - 1)
        template_extras["gh_mu_d2"] = np.zeros((dim_g,), dtype=np.float16)
        template_extras["gh_pk_d2"] = np.zeros((dim_g // 2, kd2), dtype=np.uint8)
        template_extras["gh_sc_d2"] = np.ones((kd2,), dtype=np.float16)
        if gh_ks[1] > 0 and build_v2_e is not None:
            ke2 = min(gh_ks[1], max(1, len(build_v2_e) - 1), dim_g - 1)
            template_extras["gh_mu_e2"] = np.zeros((dim_g,), dtype=np.float16)
            template_extras["gh_pk_e2"] = np.zeros((dim_g // 2, ke2), dtype=np.uint8)
            template_extras["gh_sc_e2"] = np.ones((ke2,), dtype=np.float16)
        if gh_ks[2] > 0 and build_v3_d is not None:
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
            "score_cfg": [
                list(ctx_weights), cnn_scale_idx, cnn_gate_mode, cnn_gate_alpha, cnn_gate_t, cnn_gate_s,
                cnn_softcap, pos_weight, pos_max_mult,
            ],
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        return serialize_class_bank(header, ordered), header, true_bases

    cur_caps = list(caps)
    raw_bytes, header, true_bases = _pack(cur_caps, use_hflip_flag=False)
    feasible = alloc_ok
    if len(raw_bytes) > budget_bytes:
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps, use_hflip_flag=False)
        feasible = len(raw_bytes) <= budget_bytes
    else:
        # Greedily reclaim unused slack (from conservative overhead estimates) in proportion to alloc_weights.
        full_ranks_m = [sp.k_minor for sp in raw_spectra]
        w_sum_a = max(sum(alloc_weights), 1e-9)
        w_norm_a = [w / w_sum_a for w in alloc_weights]
        min_bpc = min((sp.dim // 2 + 2 + (2 if whiten_beta > 0.0 else 0)) for sp in raw_spectra)
        while budget_bytes - len(raw_bytes) >= min_bpc:
            cands = [
                (w_norm_a[i] / max(cur_caps[i], 1e-6), i)
                for i in range(len(cur_caps))
                if w_norm_a[i] > 0.0 and cur_caps[i] < full_ranks_m[i]
            ]
            if not cands:
                break
            cands.sort(reverse=True)
            added = False
            for _, i_add in cands:
                trial = list(cur_caps)
                trial[i_add] += 1
                tb, th, t_bases = _pack(trial, use_hflip_flag=False)
                if len(tb) <= budget_bytes:
                    cur_caps, raw_bytes, header, true_bases = trial, tb, th, t_bases
                    added = True
                    break
            if not added:
                break

    ld0 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)

    enable_hflip = False
    if cal_raw_hf is not None:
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
        enable_hflip = bool(diffs and max(diffs) <= auto_hflip_thresh and pos_gate_hflip < 0.25)

    eff_cal_hf = cal_raw_hf if enable_hflip else None
    eff_ctx_hf = cal_ctx_hf if enable_hflip else None

    qcal_list = []
    for idx, (cr, cc, head) in enumerate(zip(cal_raw, cal_ctx, ld0["heads"], strict=True)):
        hf_r = eff_cal_hf[idx] if eff_cal_hf is not None else None
        hf_c = eff_ctx_hf[idx] if eff_ctx_hf is not None else None
        raw_cal = _compute_scale_components_v13(cr, cc, head, device, res_tok_hf=hf_r, ctx_tok_hf=hf_c, batch_size=32)
        tdiv = tail_div_per_scale[idx] if idx < len(tail_div_per_scale) else 0.0
        qcal_list.append(fit_tail_aware_qcal(raw_cal, tail_div=tdiv))
    del ld0
    raw_bytes, header, true_bases = _pack(cur_caps, qcal_overrides=qcal_list, use_hflip_flag=enable_hflip)

    if use_ghead and build_v2_d is not None and cal_v2_d is not None:
        ld1 = load_v11_bank(raw_bytes, device, compute_diagnostics=False)
        _, cal_hm = score_v14_bank(
            cal_raw, cal_ctx, ld1, device,
            test_raw_hf=eff_cal_hf, test_ctx_hf=eff_ctx_hf,
            pos_tok_a=pos_cal_a, pos_tok_b=pos_cal_b,
            ctx_weights=ctx_weights,
            cnn_scale_idx=cnn_scale_idx, cnn_gate_mode=cnn_gate_mode,
            cnn_gate_alpha=cnn_gate_alpha, cnn_gate_t=cnn_gate_t, cnn_gate_s=cnn_gate_s,
            cnn_softcap=cnn_softcap,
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


def run_category_v14(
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
    cf = extract_v13_features(cal_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, extract_hflip_tta=True, batch_size=batch_size)
    tf = extract_v13_features(test_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, extract_hflip_tta=True, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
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

    cal_hf_r = [cf["v2_392_hf"], cf["v2_784_hf"], cf["v3_896_hf"], cf["cnn_448_hf"]]
    cal_hf_c = [cf_nb392_hf, cf["v2_784_hf"], cf["v3_896_hf"], None]
    tst_hf_r = [tf["v2_392_hf"], tf["v2_784_hf"], tf["v3_896_hf"], tf["cnn_448_hf"]]
    tst_hf_c = [tf_nb392_hf, tf["v2_784_hf"], tf["v3_896_hf"], None]

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _run_arm(tag: str, **kw) -> None:
        t_e = perf_counter()
        use_hf = kw.get("use_hf", False)
        enc = encode_v14_bank(
            rs4, cs4, br4, bc4, cr4, cc4,
            cal_raw_hf=(cal_hf_r if use_hf else None),
            cal_ctx_hf=(cal_hf_c if use_hf else None),
            pos_sp_a=sp_v2_392, pos_build_a=bf["v2_392"], pos_cal_a=cf["v2_392"],
            build_v2_d=bf["v2_deep"], build_v2_e=bf["v2_early"], build_v3_d=bf["v3_deep"],
            cal_v2_d=cf["v2_deep"], cal_v2_e=cf["v2_early"], cal_v3_d=cf["v3_deep"],
            scale_weights=kw["sw"], alloc_weights=kw["aw"], ctx_weights=(0.28, 0.16, 0.16, 0.0),
            tail_div_per_scale=kw.get("tdiv", (0.0, 0.0, 0.0, 2.5)),
            pos_weight=kw.get("pos_w", 0.65), pos_max_mult=kw.get("pos_mult", 1.00),
            cnn_gate_alpha=kw.get("galpha", 0.0),
            cnn_gate_t=kw.get("gt", 1.3), cnn_gate_s=kw.get("gs", 0.35),
            cnn_softcap=kw.get("scap", 0.0),
            gh_ks=kw.get("gh_ks", (12, 8, 12)),
            budget_bytes=256 * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v11_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v14_bank(
            tr4, tc4, ld, device,
            test_raw_hf=(tst_hf_r if use_hf else None),
            test_ctx_hf=(tst_hf_c if use_hf else None),
            pos_tok_a=tf["v2_392"],
            v2_deep=tf["v2_deep"], v2_early=tf["v2_early"], v3_deep=tf["v3_deep"],
            ctx_weights=(0.28, 0.16, 0.16, 0.0),
            cnn_scale_idx=3,
            cnn_gate_alpha=kw.get("galpha", 0.0),
            cnn_gate_t=kw.get("gt", 1.3), cnn_gate_s=kw.get("gs", 0.35),
            cnn_softcap=kw.get("scap", 0.0),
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

    # 1. Direct 1-variable test: V13_tight_a00_w28 + 0-Byte CNN Heavy-Tail Calibration (tail_div=2.5)
    _run_arm(
        "V14_tailcal_w28_256k",
        sw=(0.18, 0.30, 0.36, 0.28), aw=(0.18, 0.30, 0.37, 0.15),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.3, gs=0.35,
    )
    # 2. Stronger gated CNN boost (w_cnn=0.38, gt=1.4) + Heavy-Tail Calibration
    _run_arm(
        "V14_tailcal_w38_t14_256k",
        sw=(0.18, 0.30, 0.36, 0.38), aw=(0.18, 0.30, 0.37, 0.15),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.4, gs=0.35,
    )
    # 3. Even stronger gated CNN boost (w_cnn=0.48, gt=1.6, gs=0.40) + Heavy-Tail Calibration
    _run_arm(
        "V14_tailcal_w48_t16_256k",
        sw=(0.18, 0.30, 0.36, 0.48), aw=(0.18, 0.30, 0.37, 0.15),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.6, gs=0.40,
    )
    # 4. Lean CNN Budget (aw_cnn=0.08 -> +10 KiB / +25 cols back to DINOv2_784 & DINOv3_896!)
    _run_arm(
        "V14_tailcal_leancnn_w38_256k",
        sw=(0.18, 0.30, 0.36, 0.38), aw=(0.18, 0.32, 0.42, 0.08),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.4, gs=0.35,
    )
    # 5. Smooth CNN Spike Cap (6.0 * tanh(z_cnn / 6.0)) + w_cnn=0.38 + Heavy-Tail Calibration
    _run_arm(
        "V14_tailcal_scap6_w38_256k",
        sw=(0.18, 0.30, 0.36, 0.38), aw=(0.18, 0.30, 0.37, 0.15),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.4, gs=0.35, scap=6.0,
    )
    # 6. Heavy-Tail Calibration on ALL 4 scales (tdiv=2.5 on ViT + CNN)
    _run_arm(
        "V14_tailcal_all4_w38_256k",
        sw=(0.18, 0.30, 0.36, 0.38), aw=(0.18, 0.30, 0.37, 0.15),
        tdiv=(2.5, 2.5, 2.5, 2.5), gt=1.4, gs=0.35,
    )
    # 7. Arm 2 + 0-Byte Auto-Symmetry H-Flip TTA
    _run_arm(
        "V14_tailcal_w38_autohflip_256k",
        sw=(0.18, 0.30, 0.36, 0.38), aw=(0.18, 0.30, 0.37, 0.15),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.4, gs=0.35, use_hf=True,
    )
    # 8. Arm 4 (Lean CNN) + SoftCap + 0-Byte Auto-Symmetry H-Flip TTA
    _run_arm(
        "V14_tailcal_lean_scap6_hflip_256k",
        sw=(0.18, 0.30, 0.36, 0.38), aw=(0.18, 0.32, 0.42, 0.08),
        tdiv=(0.0, 0.0, 0.0, 2.5), gt=1.4, gs=0.35, scap=6.0, use_hf=True,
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

    out_dir = ROOT / f"outputs_v14_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)
    enc_cnn = load_offline_wrn50_l12(ENC_WRN50_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v14(ds, cat, enc_v2, enc_v3, enc_cnn, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    main()
