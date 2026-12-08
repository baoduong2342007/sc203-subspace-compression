"""Mathematical mechanisms, diagnostics, and dataset audits for SC203 Stage 8 (strictly additive).

Zero edits to locked Stage 4 core files. Provides:
  - Generalized S2 GPTQ with H_lambda = diag(H) + lambda * (H - diag(H)),
    H = I, actorder ablation (desc / natural / asc), gamma sweep, S1-diagH
    weighted clipping, S1+S2 combined, and {raw, left_dct, dct_2d} x {rtn, gptq}.
  - Exact bitwise sanity gate verifying codes(H_0) == codes(I) == codes(RTN_f64).
  - Dead-zone energy fraction rho_dead(u) for Theorem M1.2.
  - Exact Theorem M3.1 post-QR leakage upper bound audit alongside Stage 6
    3-term signed spectral leakage on both build-normal and held-out test-normal.
  - Entropy coding round-trip & latency audit (zlib + optional zstd).
  - Identity-index bootstrap diagnostic separating quantile-grid error,
    nonlinear bootstrap bias, and Monte Carlo SE.
  - Blur & fusion micro-controls (none, box3, k3_s4, true_gauss_k25_s4).
  - MVTec AD full-frame loader & exact center-crop GT loss audit.
  - KolektorSDD2 official train/test downloader & loader for pre-locked holdout.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
from typing import Any
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from .datasets_extra import download_file_resumable, load_locked_manifest_split, safe_extract_archive
from .metrics import (
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    exact_aupro_reference,
)
from .runners.stage7_v3_optim import (
    S2_GAMMA,
    _compute_gptq_upper_inv_factor,
    _pack_int4_signed,
)

S1_ALPHAS: tuple[float, ...] = (1.00, 0.95, 0.90, 0.80, 0.70, 0.65, 0.60)
from .subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    allocate_columns_for_budget,
    dct2_matrix,
    gaussian_blur_separable,
    mtop1p_score,
    quantize_pack_int4_columns,
    score_single_scale_tokens,
    select_basis,
    serialize_class_bank,
)

KOLEKTORSDD2_URL = "https://go.vicos.si/kolektorsdd2"


# ---------------------------------------------------------------------------
# Generalized S2 GPTQ (H_lambda, H=I, actorder, gamma, S1-diagH, S1+S2, transform x solver)
# ---------------------------------------------------------------------------


def _build_hessian_in_transform_space(
    cov_f64: torch.Tensor,
    *,
    transform: str,
    gamma: float,
    hessian_mode: str,
    offdiag_lambda: float,
) -> torch.Tensor:
    dim = int(cov_f64.shape[0])
    cov_cpu = 0.5 * (
        cov_f64.to(device=torch.device("cpu"), dtype=torch.float64)
        + cov_f64.to(device=torch.device("cpu"), dtype=torch.float64).T
    )
    if transform in ("left_dct", "dct_2d"):
        c_d = dct2_matrix(dim, dtype=torch.float64)
        h_raw = c_d @ cov_cpu @ c_d.T
    elif transform == "raw":
        h_raw = cov_cpu.clone()
    else:
        raise ValueError(f"Unsupported transform: {transform}")
    h_raw = 0.5 * (h_raw + h_raw.T)

    if gamma > 0.0:
        damp = float(gamma) * float(torch.trace(cov_cpu).item()) / float(dim)
        if damp <= 0.0:
            damp = 1e-12
        h_raw.diagonal().add_(damp)
    else:
        # Ensure strict numerical SPD even at gamma = 0
        h_raw.diagonal().add_(1e-12)

    if hessian_mode == "full":
        return h_raw
    if hessian_mode == "identity":
        return torch.eye(dim, dtype=torch.float64)
    if hessian_mode == "diag":
        return torch.diag(torch.diagonal(h_raw).clamp_min(1e-12))
    if hessian_mode == "interp":
        lam = float(offdiag_lambda)
        if not (0.0 <= lam <= 1.0):
            raise ValueError(f"offdiag_lambda must lie in [0, 1], got {lam}")
        h_diag = torch.diag(torch.diagonal(h_raw).clamp_min(1e-12))
        return h_diag + lam * (h_raw - h_diag)
    raise ValueError(f"Unsupported hessian_mode: {hessian_mode}")


def _choose_s1_clipped_scales(
    v_32: torch.Tensor,
    *,
    weights_d: torch.Tensor | None = None,
    alphas: tuple[float, ...] = S1_ALPHAS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Per-column MSE-optimal (or diag(H)-weighted MSE-optimal) INT4 clipping scales in FP16."""
    dim, cols = int(v_32.shape[0]), int(v_32.shape[1])
    if cols == 0:
        return torch.zeros((0,), dtype=torch.float16), {"mean_alpha": 1.0, "alpha_counts": {}}

    x = v_32.float().cpu()
    max_abs = x.abs().amax(dim=0)  # (cols,)
    w_col = (
        torch.ones((dim, 1), dtype=torch.float64)
        if weights_d is None
        else weights_d.to(device=torch.device("cpu"), dtype=torch.float64).reshape(dim, 1).clamp_min(0.0)
    )
    x64 = x.to(dtype=torch.float64)

    best_err = torch.full((cols,), float("inf"), dtype=torch.float64)
    best_scales_fp16 = torch.ones((cols,), dtype=torch.float16)
    best_alpha = torch.ones((cols,), dtype=torch.float64)

    # Iterate descending so ties keep larger alpha (exact Stage 7 tie-break rule)
    for alpha in sorted((float(a) for a in alphas), reverse=True):
        sc_fp16 = ((alpha * max_abs) / 7.0).clamp_min(1e-7).to(torch.float16)
        sc_eff = sc_fp16.float().clamp_min(1e-7).to(torch.float64)
        q = torch.round(x64 / sc_eff[None, :]).clamp(-7.0, 7.0)
        recon = q * sc_eff[None, :]
        err = (w_col * (x64 - recon).square()).sum(dim=0)
        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_scales_fp16 = torch.where(better, sc_fp16, best_scales_fp16)
            best_alpha = torch.where(better, torch.full_like(best_alpha, alpha), best_alpha)

    counts: dict[str, int] = {}
    for a in sorted((float(v) for v in alphas), reverse=True):
        counts[f"{a:.2f}"] = int((best_alpha == a).sum().item())
    return best_scales_fp16, {"mean_alpha": float(best_alpha.mean().item()), "alpha_counts": counts}


def quantize_s1_diagh_clip_columns(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    gamma: float = S2_GAMMA,
    alphas: tuple[float, ...] = S1_ALPHAS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """S1-diagH: Left-DCT + per-column diag(H)-weighted MSE-optimal INT4 clipping (RTN)."""
    dim, cols = int(u_true.shape[0]), int(u_true.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return (
            np.zeros((packed_rows, 0), dtype=np.uint8),
            np.zeros((0,), dtype=np.float16),
            {"mean_alpha": 1.0, "alpha_counts": {}},
        )
    c_d_32 = dct2_matrix(dim, dtype=torch.float32)
    v_32 = c_d_32 @ u_true.float().cpu()
    h_mat = _build_hessian_in_transform_space(
        cov_f64, transform="left_dct", gamma=gamma, hessian_mode="full", offdiag_lambda=1.0
    )
    weights_d = torch.diagonal(h_mat)
    scales_fp16, diag = _choose_s1_clipped_scales(v_32, weights_d=weights_d, alphas=alphas)
    s_eff = scales_fp16.float().clamp_min(1e-7).to(torch.float64)
    c_d_64 = dct2_matrix(dim, dtype=torch.float64)
    v_64 = c_d_64 @ u_true.to(device=torch.device("cpu"), dtype=torch.float64)
    q_signed = torch.round(v_64 / s_eff[None, :]).clamp(-7.0, 7.0).to(torch.int16)
    packed, sc_np = _pack_int4_signed(q_signed, scales_fp16)
    return packed, sc_np, diag


def quantize_s2_gptq_generalized(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    transform: str = "left_dct",
    solver: str = "gptq",
    hessian_mode: str = "full",
    offdiag_lambda: float = 1.0,
    gamma: float = S2_GAMMA,
    order_mode: str = "desc",
    use_s1_clip: bool = False,
    s1_diag_weighted: bool = False,
    alphas: tuple[float, ...] = S1_ALPHAS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generalized Stage 8 INT4 quantizer covering all S2 mechanism & factorial arms.

    - Exact parity with Stage 7 `quantize_s2_gptq_columns` when:
      transform='left_dct', solver='gptq', hessian_mode='full' (or 'interp' with lambda=1.0),
      gamma=0.01, order_mode='desc', use_s1_clip=False.
    - Bitwise identity gate: when solver='gptq' and hessian_mode in {'diag', 'identity'}
      (or 'interp' with offdiag_lambda=0.0) and use_s1_clip=False, R is diagonal so
      R_{i,i+1:} == 0 and output codes match solver='rtn' on the exact same float64 tensor!
    """
    if transform not in ("left_dct", "raw", "dct_2d"):
        raise ValueError(f"Unsupported transform: {transform}")
    if solver not in ("gptq", "rtn"):
        raise ValueError(f"Unsupported solver: {solver}")
    if order_mode not in ("desc", "natural", "asc"):
        raise ValueError(f"Unsupported order_mode: {order_mode}")

    dim, cols = int(u_true.shape[0]), int(u_true.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return (
            np.zeros((packed_rows, 0), dtype=np.uint8),
            np.zeros((0,), dtype=np.float16),
            {
                "transform": transform,
                "solver": solver,
                "hessian_mode": hessian_mode,
                "offdiag_lambda": float(offdiag_lambda),
                "gamma": float(gamma),
                "order_mode": order_mode,
                "overflow_rate": 0.0,
                "boundary_rate": 0.0,
                "extra_jitter": 0.0,
                "r_diag_min": 1.0,
            },
        )

    u_cpu_32 = u_true.float().cpu()
    u_cpu_64 = u_true.to(device=torch.device("cpu"), dtype=torch.float64)

    if transform == "left_dct":
        v_32 = dct2_matrix(dim, dtype=torch.float32) @ u_cpu_32
        v_64 = dct2_matrix(dim, dtype=torch.float64) @ u_cpu_64
    elif transform == "dct_2d":
        v_32 = (dct2_matrix(dim, dtype=torch.float32) @ u_cpu_32) @ dct2_matrix(cols, dtype=torch.float32).T
        v_64 = (dct2_matrix(dim, dtype=torch.float64) @ u_cpu_64) @ dct2_matrix(cols, dtype=torch.float64).T
    else:  # raw
        v_32 = u_cpu_32
        v_64 = u_cpu_64

    h_mat = _build_hessian_in_transform_space(
        cov_f64,
        transform=transform,
        gamma=gamma,
        hessian_mode=hessian_mode,
        offdiag_lambda=offdiag_lambda,
    )

    clip_diag: dict[str, Any] = {"mean_alpha": 1.0}
    if use_s1_clip:
        w_d = torch.diagonal(h_mat) if s1_diag_weighted else None
        scales_fp16, clip_diag = _choose_s1_clipped_scales(v_32, weights_d=w_d, alphas=alphas)
    else:
        scales_fp16 = (v_32.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
    s_eff = scales_fp16.float().clamp_min(1e-7).to(torch.float64)

    total_elems = dim * cols
    if solver == "rtn":
        overflow_count = int((v_64.abs() > 7.0 * s_eff[None, :]).sum().item())
        q_nat = torch.round(v_64 / s_eff[None, :]).clamp(-7.0, 7.0).to(torch.int16)
        boundary_count = int((q_nat.abs() == 7).sum().item())
        packed, sc_np = _pack_int4_signed(q_nat, scales_fp16)
        return packed, sc_np, {
            "transform": transform,
            "solver": solver,
            "hessian_mode": hessian_mode,
            "offdiag_lambda": float(offdiag_lambda),
            "gamma": float(gamma),
            "order_mode": order_mode,
            "overflow_rate": float(overflow_count) / float(max(total_elems, 1)),
            "boundary_rate": float(boundary_count) / float(max(total_elems, 1)),
            "extra_jitter": 0.0,
            "r_diag_min": 1.0,
            "mean_alpha": float(clip_diag.get("mean_alpha", 1.0)),
        }

    # Determine permutation order
    diag_h = torch.diagonal(h_mat).tolist()
    if order_mode == "desc":
        perm_list = sorted(range(dim), key=lambda i: (-float(diag_h[i]), i))
    elif order_mode == "asc":
        perm_list = sorted(range(dim), key=lambda i: (float(diag_h[i]), i))
    else:  # natural
        perm_list = list(range(dim))
    perm = torch.tensor(perm_list, dtype=torch.long)

    h_p = h_mat[perm][:, perm]
    w_p = v_64[perm, :].clone()
    r_mat, extra_jitter = _compute_gptq_upper_inv_factor(h_p)

    q_p = torch.empty((dim, cols), dtype=torch.int16)
    overflow_count = 0
    boundary_count = 0
    for i in range(dim):
        w_i = w_p[i, :]
        overflow_count += int((w_i.abs() > 7.0 * s_eff).sum().item())
        q_i = torch.round(w_i / s_eff).clamp(-7.0, 7.0)
        boundary_count += int((q_i.abs() == 7.0).sum().item())
        q_p[i, :] = q_i.to(torch.int16)
        w_hat_i = q_i * s_eff
        err_i = (w_i - w_hat_i) / r_mat[i, i]
        if i + 1 < dim:
            w_p[i + 1 :, :] -= r_mat[i, i + 1 :].unsqueeze(1) * err_i.unsqueeze(0)

    q_nat = torch.empty_like(q_p)
    q_nat[perm, :] = q_p
    packed, sc_np = _pack_int4_signed(q_nat, scales_fp16)
    return packed, sc_np, {
        "transform": transform,
        "solver": solver,
        "hessian_mode": hessian_mode,
        "offdiag_lambda": float(offdiag_lambda),
        "gamma": float(gamma),
        "order_mode": order_mode,
        "overflow_rate": float(overflow_count) / float(max(total_elems, 1)),
        "boundary_rate": float(boundary_count) / float(max(total_elems, 1)),
        "extra_jitter": float(extra_jitter),
        "r_diag_min": float(torch.diagonal(r_mat).abs().min().item()),
        "mean_alpha": float(clip_diag.get("mean_alpha", 1.0)),
    }


def verify_diag_h_bitwise_gate(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    gamma: float = S2_GAMMA,
) -> dict[str, Any]:
    """Mandatory Session 0 gate: verify codes(H_0) == codes(I) == codes(RTN_f64) bitwise
    and codes(H_1) == codes(S2_stage7) bitwise."""
    from .runners.stage7_v3_optim import quantize_s2_gptq_columns

    p_rtn, s_rtn, _ = quantize_s2_gptq_generalized(u_true, cov_f64, transform="left_dct", solver="rtn", gamma=gamma)
    p_eye, s_eye, _ = quantize_s2_gptq_generalized(
        u_true, cov_f64, transform="left_dct", solver="gptq", hessian_mode="identity", gamma=gamma
    )
    p_diag, s_diag, _ = quantize_s2_gptq_generalized(
        u_true, cov_f64, transform="left_dct", solver="gptq", hessian_mode="diag", gamma=gamma
    )
    p_h0, s_h0, _ = quantize_s2_gptq_generalized(
        u_true, cov_f64, transform="left_dct", solver="gptq", hessian_mode="interp", offdiag_lambda=0.0, gamma=gamma
    )
    p_h1, s_h1, _ = quantize_s2_gptq_generalized(
        u_true, cov_f64, transform="left_dct", solver="gptq", hessian_mode="interp", offdiag_lambda=1.0, gamma=gamma
    )
    p_s2_ref, s_s2_ref, _ = quantize_s2_gptq_columns(u_true, cov_f64, gamma=gamma)

    # Also compare against FP32 C1 path (quantize_pack_int4_columns on C_D_32 @ u_true)
    v_32 = dct2_matrix(int(u_true.shape[0]), dtype=torch.float32) @ u_true.float().cpu()
    p_c1_f32, s_c1_f32 = quantize_pack_int4_columns(v_32)

    diag_eq_eye = bool(np.array_equal(p_diag, p_eye) and np.array_equal(s_diag, s_eye))
    diag_eq_h0 = bool(np.array_equal(p_diag, p_h0) and np.array_equal(s_diag, s_h0))
    diag_eq_rtn = bool(np.array_equal(p_diag, p_rtn) and np.array_equal(s_diag, s_rtn))
    h1_eq_s2 = bool(np.array_equal(p_h1, p_s2_ref) and np.array_equal(s_h1, s_s2_ref))
    c1_f32_byte_mismatches = int(np.count_nonzero(p_diag != p_c1_f32))
    c1_f32_scale_eq = bool(np.array_equal(s_diag, s_c1_f32))

    passed = diag_eq_eye and diag_eq_h0 and diag_eq_rtn and h1_eq_s2 and c1_f32_scale_eq
    return {
        "passed": passed,
        "diag_eq_eye": diag_eq_eye,
        "diag_eq_h0": diag_eq_h0,
        "diag_eq_rtn_f64": diag_eq_rtn,
        "h1_eq_stage7_s2": h1_eq_s2,
        "c1_f32_scale_eq": c1_f32_scale_eq,
        "c1_f32_packed_byte_mismatches": c1_f32_byte_mismatches,
    }


def encode_stage8_subspace_bank(
    spectra: list[PCASpectrum],
    covs_f64: list[torch.Tensor],
    *,
    budget_bytes: int | None,
    side_mode: str = "adaptive",
    transform: str = "left_dct",
    solver: str = "gptq",
    hessian_mode: str = "full",
    offdiag_lambda: float = 1.0,
    gamma: float = S2_GAMMA,
    order_mode: str = "desc",
    use_s1_clip: bool = False,
    s1_diag_weighted: bool = False,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    use_qr: bool = True,
    extra_meta_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode a Stage 8 INT4 subspace variant into a native `SC3B` binary container.

    Uses decoder codec `"int4_dct"` for `left_dct` and `dct_2d` (only left C_D^T is inverted
    at load time) and `"int4_raw"` for `raw`, so locked `load_class_bank` decodes it verbatim!
    """
    codec_name = "int4_raw" if transform == "raw" else "int4_dct"
    cfg = SubspaceCodecConfig(
        side_mode=side_mode,
        codec=codec_name,
        minor_strategy="contiguous",
        use_qr=use_qr,
        budget_bytes=budget_bytes,
        allocation_mode="equal",
        scale_weights=scale_weights,
    )
    caps, alloc_ok = allocate_columns_for_budget(spectra, cfg)

    def _pack_once(cur_caps: list[int]) -> tuple[bytes, dict[str, Any], list[torch.Tensor], list[dict[str, Any]]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        true_bases: list[torch.Tensor] = []
        q_diags: list[dict[str, Any]] = []

        for s_idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(
                sp, side_mode, max_cols=cap, minor_strategy="contiguous"
            )
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            packed, sc_np, q_diag = quantize_s2_gptq_generalized(
                u_true,
                covs_f64[s_idx],
                transform=transform,
                solver=solver,
                hessian_mode=hessian_mode,
                offdiag_lambda=offdiag_lambda,
                gamma=gamma,
                order_mode=order_mode,
                use_s1_clip=use_s1_clip,
                s1_diag_weighted=s1_diag_weighted,
            )
            arrs = {"mu": mu_fp16, "basis": packed, "scales": sc_np}
            sm = {
                "dim": dim,
                "m": m,
                "full_m": full_m,
                "k_top": sp.k_top,
                "side": chosen_side,
                "codec": codec_name,
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            scale_metas.append(sm)
            true_bases.append(u_true)
            q_diags.append(q_diag)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])

        header: dict[str, Any] = {
            "v": 1,
            "side_mode": cfg.side_mode,
            "codec": codec_name,
            "use_qr": cfg.use_qr,
            "minor_strategy": cfg.minor_strategy,
            "alloc": cfg.allocation_mode,
            "sw": list(cfg.scale_weights),
            "scales": scale_metas,
            "extra_arrays": {},
        }
        if extra_meta_fields:
            header["meta"] = extra_meta_fields
        raw_bytes = serialize_class_bank(header, ordered_arrs)
        return raw_bytes, header, true_bases, q_diags

    raw_bytes, header, true_bases, q_diags = _pack_once(caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header, true_bases, q_diags = _pack_once(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "q_diags": q_diags,
        "raw_bytes": len(raw_bytes),
        "slack_bytes": (int(budget_bytes) - len(raw_bytes)) if budget_bytes is not None else 0,
        "feasible": bool(feasible),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "payload_sha256": sha256(raw_bytes).hexdigest(),
    }


def make_spectrum_for_tau(spectrum: PCASpectrum, ev_threshold: float) -> PCASpectrum:
    """Recompute k_top for an arbitrary variance threshold tau from an existing PCASpectrum."""
    evals = spectrum.evals.to(dtype=torch.float64)
    total_var = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total_var
    k_top = int(torch.searchsorted(cum, torch.tensor(float(ev_threshold), dtype=torch.float64)).item()) + 1
    k_top = min(max(1, k_top), spectrum.dim)
    return PCASpectrum(
        mu=spectrum.mu,
        evals=spectrum.evals,
        evecs=spectrum.evecs,
        k_top=k_top,
        dim=spectrum.dim,
        n_tokens=spectrum.n_tokens,
        ev_threshold=float(ev_threshold),
    )


# ---------------------------------------------------------------------------
# Theorem M1.2 Dead-Zone Statistics & Theorem M3.1 Post-QR Leakage Bound
# ---------------------------------------------------------------------------


def compute_dead_zone_stats(
    mat: torch.Tensor,
    *,
    levels: int = 7,
) -> dict[str, float]:
    """Compute exact Theorem M1.2 dead-zone energy fraction rho_dead(u) = sum_{|u_i|<delta/2} u_i^2 / ||u||_2^2.

    Evaluated directly on the input matrix passed to the quantizer (raw U_m vs rotated C_D U_m).
    """
    x = mat.to(device=torch.device("cpu"), dtype=torch.float64)
    if x.ndim != 2 or x.shape[1] == 0:
        return {
            "peak_to_l2_max": 0.0,
            "peak_to_l2_mean": 0.0,
            "rho_dead_exact_max": 0.0,
            "rho_dead_exact_mean": 0.0,
            "rho_dead_exact_p95": 0.0,
            "rho_dead_fp16_max": 0.0,
            "rho_dead_fp16_mean": 0.0,
            "dead_coord_frac_mean": 0.0,
        }
    l2_sq = x.square().sum(dim=0).clamp_min(1e-18)
    l2 = torch.sqrt(l2_sq)
    linf = x.abs().amax(dim=0)
    peak_to_l2 = (linf / l2).numpy()

    # Exact delta = ||u||_inf / L
    delta_exact = (linf / float(levels)).clamp_min(1e-18)
    dead_mask_exact = x.abs() < (0.5 * delta_exact[None, :])
    rho_exact = ((x.square() * dead_mask_exact.to(torch.float64)).sum(dim=0) / l2_sq).numpy()
    dead_coord_frac = dead_mask_exact.to(torch.float64).mean(dim=0).numpy()

    # FP16 scale s = fl_16(||u||_inf / L)
    sc_fp16 = (linf.float() / float(levels)).clamp_min(1e-7).to(torch.float16).float().to(torch.float64)
    dead_mask_fp16 = x.abs() < (0.5 * sc_fp16[None, :])
    rho_fp16 = ((x.square() * dead_mask_fp16.to(torch.float64)).sum(dim=0) / l2_sq).numpy()

    return {
        "peak_to_l2_max": float(np.max(peak_to_l2)),
        "peak_to_l2_mean": float(np.mean(peak_to_l2)),
        "rho_dead_exact_max": float(np.max(rho_exact)),
        "rho_dead_exact_mean": float(np.mean(rho_exact)),
        "rho_dead_exact_p95": float(np.percentile(rho_exact, 95)),
        "rho_dead_fp16_max": float(np.max(rho_fp16)),
        "rho_dead_fp16_mean": float(np.mean(rho_fp16)),
        "dead_coord_frac_mean": float(np.mean(dead_coord_frac)),
    }


def compute_second_moment_about_mu_f64(
    tokens: torch.Tensor,
    mu: torch.Tensor,
    *,
    device: torch.device,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """Exact float64 second moment M = (1/N) sum (x - mu)(x - mu)^T."""
    flat = tokens.reshape(-1, tokens.shape[-1]) if tokens.ndim == 3 else tokens
    n_tok, dim = int(flat.shape[0]), int(flat.shape[1])
    if n_tok == 0:
        return torch.zeros((dim, dim), device=device, dtype=torch.float64)
    mu_d = mu.to(device=device, dtype=torch.float64)
    acc = torch.zeros((dim, dim), device=device, dtype=torch.float64)
    for st in range(0, n_tok, chunk_size):
        z = flat[st : st + chunk_size].to(device=device, dtype=torch.float64) - mu_d
        acc += z.T @ z
    acc = 0.5 * (acc + acc.T) / float(n_tok)
    return acc


def compute_post_qr_leakage_and_bound(
    spectrum: PCASpectrum,
    retained_indices: np.ndarray,
    u_pre_qr: torch.Tensor,
    q_mat: torch.Tensor,
    m_build: torch.Tensor,
    m_test_normal: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Exact Stage 6 3-term signed spectral leakage on build & test_normal + Theorem M3.1 upper bound."""
    dim = spectrum.dim
    k_top = spectrum.k_top
    u_all = spectrum.evecs.to(device=device, dtype=torch.float64)
    evals_bessel = spectrum.evals.to(device=device, dtype=torch.float64) * (
        max(spectrum.n_tokens - 1, 1) / float(spectrum.n_tokens)
    )
    q_d = q_mat.to(device=device, dtype=torch.float64)
    a_d = u_pre_qr.to(device=device, dtype=torch.float64)

    retained_mask = np.zeros(dim, dtype=bool)
    if len(retained_indices) > 0:
        retained_mask[retained_indices] = True
    top_mask = np.zeros(dim, dtype=bool)
    top_mask[:k_top] = True
    omit_mask = (~top_mask) & (~retained_mask)

    ret_t = torch.as_tensor(retained_mask, device=device)
    top_t = torch.as_tensor(top_mask, device=device)
    omit_t = torch.as_tensor(omit_mask, device=device)

    u_s = u_all[:, ret_t]
    p_s = u_s @ u_s.T if u_s.shape[1] > 0 else torch.zeros((dim, dim), device=device, dtype=torch.float64)
    p_q = q_d @ q_d.T if q_d.shape[1] > 0 else torch.zeros((dim, dim), device=device, dtype=torch.float64)
    proj_sq = (q_d.T @ u_all).square().sum(dim=0) if q_d.shape[1] > 0 else torch.zeros(dim, device=device, dtype=torch.float64)

    top_leak = float((evals_bessel[top_t] * proj_sq[top_t]).sum().item())
    omit_leak = float((evals_bessel[omit_t] * proj_sq[omit_t]).sum().item())
    ret_loss = -float((evals_bessel[ret_t] * (1.0 - proj_sq[ret_t])).sum().item())
    build_pred_delta = top_leak + omit_leak + ret_loss

    h_diff = p_q - p_s
    build_base_e = float((p_s * m_build).sum().item())
    build_post_e = float((p_q * m_build).sum().item())
    build_tr_delta = float((h_diff * m_build).sum().item())

    test_base_e = float((p_s * m_test_normal).sum().item())
    test_post_e = float((p_q * m_test_normal).sum().item())
    test_tr_delta = float((h_diff * m_test_normal).sum().item())
    cov_shift = float((h_diff * (m_test_normal - m_build)).sum().item())

    # Exact Theorem M3.1 upper bound on M_build:
    # L <= ||M_build^{1/2} (I - P_S) E||_F^2 / sigma_min(A)^2 <= ||M_build^{1/2} E||_F^2 / sigma_min(A)^2
    if u_s.shape[1] > 0 and a_d.shape[1] == u_s.shape[1]:
        e_mat = a_d - u_s
        sv = torch.linalg.svdvals(a_d)
        sigma_min_a = float(sv.min().item())
        e_perp = e_mat - p_s @ e_mat
        num_perp = float((e_perp * (m_build @ e_perp)).sum().clamp_min(0.0).item())
        num_full = float((e_mat * (m_build @ e_mat)).sum().clamp_min(0.0).item())
        denom = max(sigma_min_a * sigma_min_a, 1e-18)
        bound_perp = num_perp / denom
        bound_full = num_full / denom
    else:
        sigma_min_a = 1.0
        bound_perp = 0.0
        bound_full = 0.0

    return {
        "build_base_energy": build_base_e,
        "build_post_energy": build_post_e,
        "build_energy_ratio": build_post_e / max(build_base_e, 1e-12),
        "build_top_leakage": top_leak,
        "build_omitted_minor_leakage": omit_leak,
        "build_retained_minor_loss": ret_loss,
        "build_pred_delta": build_pred_delta,
        "build_tr_delta": build_tr_delta,
        "build_identity_residual": abs(build_pred_delta - build_tr_delta),
        "test_base_energy": test_base_e,
        "test_post_energy": test_post_e,
        "test_energy_ratio": test_post_e / max(test_base_e, 1e-12),
        "test_normal_mean_delta": test_tr_delta,
        "cov_shift_term": cov_shift,
        "sigma_min_pre_qr": sigma_min_a,
        "m3_bound_perp": bound_perp,
        "m3_bound_full": bound_full,
        "m3_bound_holds": float(build_tr_delta <= bound_perp + 1e-9),
    }


# ---------------------------------------------------------------------------
# Entropy Coding Audit (zlib + zstd round-trip & decompress latency)
# ---------------------------------------------------------------------------


def entropy_coding_audit(payload: bytes, *, repeats: int = 20) -> dict[str, Any]:
    """Measure raw, zlib-6, and zstd-3 compressed sizes and median decompress latency."""
    raw_b = len(payload)
    z_comp = zlib.compress(payload, level=6)
    if zlib.decompress(z_comp) != payload:
        raise RuntimeError("zlib round-trip mismatch")
    # Warmup + timed decompress
    for _ in range(3):
        _ = zlib.decompress(z_comp)
    z_times = []
    for _ in range(repeats):
        t0 = perf_counter()
        _ = zlib.decompress(z_comp)
        z_times.append((perf_counter() - t0) * 1000.0)

    out: dict[str, Any] = {
        "raw_bytes": raw_b,
        "zlib_bytes": len(z_comp),
        "zlib_ratio": float(len(z_comp)) / float(max(raw_b, 1)),
        "zlib_decompress_p50_ms": float(np.median(z_times)),
        "zstd_available": False,
        "zstd_bytes": None,
        "zstd_ratio": None,
        "zstd_decompress_p50_ms": None,
    }
    try:
        import zstandard as zstd  # type: ignore

        cctx = zstd.ZstdCompressor(level=3)
        cctx19 = zstd.ZstdCompressor(level=19)
        dctx = zstd.ZstdDecompressor()
        zs_comp = cctx.compress(payload)
        zs19_comp = cctx19.compress(payload)
        if dctx.decompress(zs_comp) != payload or dctx.decompress(zs19_comp) != payload:
            raise RuntimeError("zstd round-trip mismatch")
        for _ in range(3):
            _ = dctx.decompress(zs_comp)
        zs_times = []
        for _ in range(repeats):
            t0 = perf_counter()
            _ = dctx.decompress(zs_comp)
            zs_times.append((perf_counter() - t0) * 1000.0)
        out.update({
            "zstd_available": True,
            "zstd_bytes": len(zs_comp),
            "zstd_ratio": float(len(zs_comp)) / float(max(raw_b, 1)),
            "zstd_decompress_p50_ms": float(np.median(zs_times)),
            "zstd19_bytes": len(zs19_comp),
            "zstd19_ratio": float(len(zs19_comp)) / float(max(raw_b, 1)),
        })
    except ImportError:
        pass
    return out


# ---------------------------------------------------------------------------
# Identity-Index Bootstrap Diagnostic (separates grid error, bias, MC SE)
# ---------------------------------------------------------------------------


def identity_index_bootstrap_diagnostic(
    masks: np.ndarray,
    maps_a: np.ndarray,
    maps_b: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    fpr_cap: float = 0.05,
    n_bins: int = 512,
    n_bins_dense: int = 2048,
    n_resamples: int = 2000,
    seed: int = 20308,
) -> dict[str, float]:
    """Decompose `Boot Mean Delta - Exact CSV Delta` into:
      1. `grid_approx_err_pp`: difference at exact identity indices [0..n-1] (multiplicity=1 each);
      2. `boot_bias_pp`: nonlinear bootstrap mean shift relative to identity-index grid estimator;
      3. `mc_se_pp`: Monte Carlo standard error std(boot_deltas)/sqrt(B);
      4. `dense_grid_err_pp`: identity-index grid error at `n_bins_dense` (e.g. 2048).
    """
    masks_b = np.asarray(masks, dtype=bool)
    a_f = np.asarray(maps_a, dtype=np.float32)
    b_f = np.asarray(maps_b, dtype=np.float32)
    if labels is not None:
        lbl = np.asarray(labels, dtype=np.int64).ravel()
        valid_loc = ~((lbl == 1) & (~masks_b.reshape(len(lbl), -1).any(axis=1)))
        if not valid_loc.all():
            masks_b = masks_b[valid_loc]
            a_f = a_f[valid_loc]
            b_f = b_f[valid_loc]

    n_imgs = masks_b.shape[0]
    exact_a = 100.0 * exact_aupro_reference(masks_b, a_f, fpr_cap=fpr_cap)
    exact_b = 100.0 * exact_aupro_reference(masks_b, b_f, fpr_cap=fpr_cap)
    exact_delta = exact_a - exact_b

    ones_w = np.ones((1, n_imgs), dtype=np.float64)
    bg_a, tot_a, ov_a, rc_a = _fast_aupro_curve_per_image(masks_b, a_f, fpr_cap=fpr_cap, n_bins=n_bins)
    bg_b, tot_b, ov_b, rc_b = _fast_aupro_curve_per_image(masks_b, b_f, fpr_cap=fpr_cap, n_bins=n_bins)
    id_a = 100.0 * float(_integrate_pro_batch(bg_a, tot_a, ov_a, rc_a, ones_w, fpr_cap=fpr_cap)[0])
    id_b = 100.0 * float(_integrate_pro_batch(bg_b, tot_b, ov_b, rc_b, ones_w, fpr_cap=fpr_cap)[0])
    id_delta = id_a - id_b

    # Dense grid check
    bg_a2, tot_a2, ov_a2, rc_a2 = _fast_aupro_curve_per_image(masks_b, a_f, fpr_cap=fpr_cap, n_bins=n_bins_dense)
    bg_b2, tot_b2, ov_b2, rc_b2 = _fast_aupro_curve_per_image(masks_b, b_f, fpr_cap=fpr_cap, n_bins=n_bins_dense)
    id_a2 = 100.0 * float(_integrate_pro_batch(bg_a2, tot_a2, ov_a2, rc_a2, ones_w, fpr_cap=fpr_cap)[0])
    id_b2 = 100.0 * float(_integrate_pro_batch(bg_b2, tot_b2, ov_b2, rc_b2, ones_w, fpr_cap=fpr_cap)[0])
    id_delta_dense = id_a2 - id_b2

    rng = np.random.default_rng(seed)
    probs = np.full(n_imgs, 1.0 / n_imgs, dtype=np.float64)
    weights = rng.multinomial(n_imgs, probs, size=n_resamples).astype(np.float64)
    boot_a = 100.0 * _integrate_pro_batch(bg_a, tot_a, ov_a, rc_a, weights, fpr_cap=fpr_cap)
    boot_b = 100.0 * _integrate_pro_batch(bg_b, tot_b, ov_b, rc_b, weights, fpr_cap=fpr_cap)
    boot_deltas = boot_a - boot_b
    valid = boot_deltas[np.isfinite(boot_deltas)]
    boot_mean = float(np.mean(valid))
    mc_se = float(np.std(valid, ddof=1) / math.sqrt(max(valid.size, 1)))

    return {
        "exact_aupro_a_pct": exact_a,
        "exact_aupro_b_pct": exact_b,
        "exact_delta_pp": exact_delta,
        "grid_identity_aupro_a_pct": id_a,
        "grid_identity_aupro_b_pct": id_b,
        "grid_identity_delta_pp": id_delta,
        "grid_approx_err_pp": id_delta - exact_delta,
        "dense_grid_approx_err_pp": id_delta_dense - exact_delta,
        "boot_mean_delta_pp": boot_mean,
        "boot_bias_vs_grid_id_pp": boot_mean - id_delta,
        "total_shift_vs_exact_pp": boot_mean - exact_delta,
        "mc_se_pp": mc_se,
        "n_valid_resamples": int(valid.size),
    }


# ---------------------------------------------------------------------------
# Blur & Fusion Micro-Control Scorer
# ---------------------------------------------------------------------------


def _apply_blur_mode(maps: torch.Tensor, blur_mode: str) -> torch.Tensor:
    if blur_mode == "none":
        return maps
    if blur_mode == "gaussian_k3_s4":
        return gaussian_blur_separable(maps, k_size=3, sigma=4.0)
    if blur_mode == "gaussian_k25_s4":
        return gaussian_blur_separable(maps, k_size=25, sigma=4.0)
    if blur_mode == "box3":
        x = maps if maps.ndim == 4 else maps.unsqueeze(1)
        k1 = torch.full((3,), 1.0 / 3.0, device=x.device, dtype=torch.float32)
        x = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, 1, 1), mode="replicate"), k1.view(1, 1, -1, 1))
        return x if maps.ndim == 4 else x.squeeze(1)
    raise ValueError(f"Unknown blur_mode: {blur_mode}")


@torch.no_grad()
def score_multiscale_with_controls(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict[str, Any],
    device: torch.device,
    *,
    blur_mode: str = "gaussian_k3_s4",
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    mtop1p_frac: float = 0.01,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, scale_weights, strict=True):
        raw_map = score_single_scale_tokens(tok, head, device, batch_size=batch_size)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        up = _apply_blur_mode(up, blur_mode)
        fused = (w * up) if fused is None else (fused + w * up)
    return mtop1p_score(fused, frac=mtop1p_frac), fused


# ---------------------------------------------------------------------------
# Class-Level Statistical Inference (Stratified BCa + Percentile + Sign-Flip + W/T/L)
# ---------------------------------------------------------------------------


def stratified_class_level_inference(
    deltas_by_stratum: dict[str, dict[str, float]],
    *,
    stratum_weights: dict[str, float] | None = None,
    n_resamples: int = 10_000,
    tie_margin_pp: float = 0.50,
    seed: int = 20308,
) -> dict[str, Any]:
    """Stratified paired class-level BCa bootstrap, percentile CI, sign-flip permutation, and W/T/L.

    Preserves exact stratum weights (default equal-dataset macro: 0.5 MVTec + 0.5 VisA)
    across the point estimate, bootstrap resamples, stratified influence-function BCa
    acceleration, and stratified sign-flip permutation test.
    """
    strata = sorted(deltas_by_stratum.keys())
    if not strata:
        raise ValueError("deltas_by_stratum must be nonempty")
    if stratum_weights is None:
        weights = {s: 1.0 / float(len(strata)) for s in strata}
    else:
        w_sum = sum(float(stratum_weights[s]) for s in strata)
        weights = {s: float(stratum_weights[s]) / w_sum for s in strata}

    arrs = {s: np.asarray([float(v) for v in deltas_by_stratum[s].values()], dtype=np.float64) for s in strata}
    obs = sum(weights[s] * float(np.mean(arrs[s])) for s in strata)

    rng = np.random.default_rng(seed)
    boot = np.zeros(n_resamples, dtype=np.float64)
    flips = np.zeros(n_resamples, dtype=np.float64)
    for s in strata:
        d = arrs[s]
        n_s = d.size
        idx = rng.integers(0, n_s, size=(n_resamples, n_s))
        boot += weights[s] * d[idx].mean(axis=1)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n_s))
        flips += weights[s] * (signs * d[None, :]).mean(axis=1)

    pct_lo = float(np.percentile(boot, 2.5))
    pct_hi = float(np.percentile(boot, 97.5))

    # Stratified empirical influence function for BCa acceleration
    psi_list = []
    loco_vals = []
    for s in strata:
        d = arrs[s]
        n_s = d.size
        mu_s = float(np.mean(d))
        psi_list.append(weights[s] * (d - mu_s) / float(n_s))
        if n_s > 1:
            for i in range(n_s):
                loo_s = (n_s * mu_s - d[i]) / float(n_s - 1)
                loco_vals.append(obs - weights[s] * mu_s + weights[s] * loo_s)
    psi = np.concatenate(psi_list)
    denom = float(np.sum(psi * psi))
    accel = 0.0 if denom <= 1e-24 else float(np.sum(psi**3) / (6.0 * (denom**1.5)))

    nd = NormalDist()
    prop_lt = float(np.mean(boot < obs))
    prop_lt = min(max(prop_lt, 0.5 / n_resamples), 1.0 - 0.5 / n_resamples)
    z0 = nd.inv_cdf(prop_lt)

    def _bca_q(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - accel * num
        if abs(den) < 1e-12:
            return 0.025 if z_alpha < 0 else 0.975
        p = nd.cdf(z0 + num / den)
        return min(max(p, 0.0), 1.0)

    q_lo = _bca_q(nd.inv_cdf(0.025))
    q_hi = _bca_q(nd.inv_cdf(0.975))
    bca_lo = float(np.quantile(boot, q_lo))
    bca_hi = float(np.quantile(boot, q_hi))

    # Two-sided stratified sign-flip p-value: (1 + #{|T*| >= |T_obs|}) / (B + 1)
    p_signflip = float((1 + int(np.sum(np.abs(flips) >= abs(obs) - 1e-12))) / float(n_resamples + 1))

    # Win / Tie / Loss & worst/best class
    flat_pairs: list[tuple[str, float]] = []
    for s in strata:
        for cname, val in deltas_by_stratum[s].items():
            flat_pairs.append((f"{s}/{cname}", float(val)))
    wins = sum(1 for _, v in flat_pairs if v > tie_margin_pp)
    losses = sum(1 for _, v in flat_pairs if v < -tie_margin_pp)
    ties = len(flat_pairs) - wins - losses
    worst_cat, worst_val = min(flat_pairs, key=lambda kv: kv[1])
    best_cat, best_val = max(flat_pairs, key=lambda kv: kv[1])

    return {
        "obs_weighted_mean_pp": float(obs),
        "stratum_weights": weights,
        "percentile_ci95_low_pp": pct_lo,
        "percentile_ci95_high_pp": pct_hi,
        "bca_ci95_low_pp": bca_lo,
        "bca_ci95_high_pp": bca_hi,
        "bca_z0": float(z0),
        "bca_accel": float(accel),
        "signflip_p_two_sided": p_signflip,
        "loco_min_pp": float(min(loco_vals)) if loco_vals else float(obs),
        "loco_max_pp": float(max(loco_vals)) if loco_vals else float(obs),
        "wins_gt_margin": int(wins),
        "ties_within_margin": int(ties),
        "losses_lt_neg_margin": int(losses),
        "tie_margin_pp": float(tie_margin_pp),
        "worst_class": worst_cat,
        "worst_delta_pp": float(worst_val),
        "best_class": best_cat,
        "best_delta_pp": float(best_val),
        "n_classes_total": len(flat_pairs),
        "n_resamples": int(n_resamples),
    }


# ---------------------------------------------------------------------------
# MVTec AD Full-Frame Loader & Exact Center-Crop GT Loss Audit
# ---------------------------------------------------------------------------


def load_mvtec_full_frame_split(
    mvtec_dir: Path,
    manifest_path: Path,
    *,
    out_size: tuple[int, int] = (224, 224),
) -> dict[str, Any]:
    """Load the exact locked MVTec AD manifest split with `full-frame` preprocessing & masks."""
    return load_locked_manifest_split(
        manifest_path,
        mvtec_dir,
        mask_size=out_size,
        preprocessing="full-frame",
    )


def compute_mvtec_crop_loss_audit(
    mvtec_dir: Path,
    manifest_path: Path,
    *,
    out_size: tuple[int, int] = (224, 224),
) -> dict[str, Any]:
    """Quantify exact GT defect area and connected regions lost by 8/7x center-crop vs full-frame."""
    crop_split = load_locked_manifest_split(
        manifest_path,
        mvtec_dir,
        mask_size=out_size,
        preprocessing="center-crop",
    )
    n_def_masks = 0
    total_orig_area = 0
    total_kept_area = 0
    imgs_partial_crop = 0
    imgs_total_loss = 0
    orig_regions_total = 0
    regions_lost_total = 0

    for mp in crop_split["orig_mask_paths"]:
        if mp is None:
            continue
        with Image.open(mp) as m_im:
            orig_gray = m_im.convert("L")
            w_o, h_o = orig_gray.size
            orig_bin = np.asarray(orig_gray) > 0
            area_o = int(orig_bin.sum())
            if area_o == 0:
                continue
            n_def_masks += 1
            # Exact 8/7x center crop region in original pixel coordinates:
            # Image is resized to (resize_side, resize_side) where resize_side = round(side * 8/7),
            # then center-cropped to (side, side) -> keeps inner fraction 7/8 = 0.875 on both axes.
            # Evaluate directly at exact same discrete resize + crop geometry on a 784 grid:
            r_side = round(784 * 8 / 7)
            resized = orig_gray.resize((r_side, r_side), Image.Resampling.NEAREST)
            r_bin = np.asarray(resized) > 0
            left = (r_side - 784) // 2
            top = (r_side - 784) // 2
            c_bin = r_bin[top : top + 784, left : left + 784]

            area_r = int(r_bin.sum())
            area_c = int(c_bin.sum())
            total_orig_area += area_r
            total_kept_area += area_c
            if area_c < area_r:
                imgs_partial_crop += 1
            if area_c == 0 and area_r > 0:
                imgs_total_loss += 1

            labeled, n_reg = ndimage.label(r_bin, structure=np.ones((3, 3), dtype=bool))
            orig_regions_total += int(n_reg)
            kept_ids = set(np.unique(labeled[top : top + 784, left : left + 784]).tolist())
            kept_ids.discard(0)
            regions_lost_total += int(n_reg - len(kept_ids))

    area_lost_pct = 100.0 * (1.0 - float(total_kept_area) / float(max(total_orig_area, 1)))
    return {
        "category": crop_split["category"],
        "n_defect_masks": n_def_masks,
        "imgs_partial_crop": imgs_partial_crop,
        "imgs_total_loss": imgs_total_loss,
        "orig_regions_total": orig_regions_total,
        "regions_completely_lost": regions_lost_total,
        "gt_area_lost_pct": area_lost_pct,
    }


# ---------------------------------------------------------------------------
# KolektorSDD2 Official Downloader & Pre-Locked Holdout Loader
# ---------------------------------------------------------------------------


def ensure_kolektorsdd2(datasets_root: Path, *, delete_archive: bool = True) -> Path:
    """Download and extract official KolektorSDD2 dataset if not present."""
    ds_dir = Path(datasets_root) / "kolektorsdd2"
    marker = ds_dir / ".EXTRACTED_OK"
    if marker.is_file():
        return ds_dir
    ds_dir.mkdir(parents=True, exist_ok=True)
    # Check if already manually extracted
    if (ds_dir / "train").is_dir() and (ds_dir / "test").is_dir():
        marker.write_text("ok\n", encoding="utf-8")
        return ds_dir

    arch = Path(datasets_root) / "KolektorSDD2.zip"
    if not arch.is_file():
        download_file_resumable(KOLEKTORSDD2_URL, arch)
    safe_extract_archive(arch, ds_dir)
    if delete_archive:
        arch.unlink(missing_ok=True)

    # Flatten nested folder if zip created KolektorSDD2/train
    if not (ds_dir / "train").is_dir():
        for sub in ds_dir.iterdir():
            if sub.is_dir() and (sub / "train").is_dir() and (sub / "test").is_dir():
                for child in list(sub.iterdir()):
                    child.rename(ds_dir / child.name)
                break
    if not ((ds_dir / "train").is_dir() and (ds_dir / "test").is_dir()):
        raise FileNotFoundError(f"KolektorSDD2 train/test directories not found under {ds_dir}")
    marker.write_text("ok\n", encoding="utf-8")
    return ds_dir


def load_kolektorsdd2_split(
    dataset_dir: Path,
    *,
    max_build: int = 128,
    seed: int = 20308,
    out_size: tuple[int, int] = (224, 224),
) -> dict[str, Any]:
    """Load official KolektorSDD2 split (normal-only build from `train/`, full `test/` evaluation)."""
    train_dir = Path(dataset_dir) / "train"
    test_dir = Path(dataset_dir) / "test"
    if not (train_dir.is_dir() and test_dir.is_dir()):
        raise FileNotFoundError(f"Missing KolektorSDD2 train/test in {dataset_dir}")

    def _collect(folder: Path) -> list[tuple[Path, Path, bool]]:
        items: list[tuple[Path, Path, bool]] = []
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() != ".png":
                continue
            # Official KolektorSDD2.zip includes accidental duplicate files
            # (`train/10301 (copy).png` and `train/10301_GT (copy).png`).
            # Keep only canonical numeric sample PNGs paired with `<id>_GT.png`.
            if not p.stem.isdigit():
                continue
            gt_p = folder / f"{p.stem}_GT.png"
            if not gt_p.is_file():
                raise FileNotFoundError(f"Missing GT mask for {p}")
            with Image.open(gt_p) as m_im:
                is_anom = bool((np.asarray(m_im.convert("L")) > 0).any())
            items.append((p, gt_p, is_anom))
        if not items:
            raise FileNotFoundError(f"No canonical KolektorSDD2 PNG pairs found in {folder}")
        return items

    train_items = _collect(train_dir)
    test_items = _collect(test_dir)
    train_good = [p for p, _, is_anom in train_items if not is_anom]

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_good))
    build_idx = np.sort(order[: min(max_build, len(train_good))])
    build_paths = [train_good[int(i)] for i in build_idx]

    test_paths: list[Path] = []
    test_labels: list[int] = []
    test_masks = np.zeros((len(test_items), out_size[0], out_size[1]), dtype=bool)
    for i, (p, gt_p, is_anom) in enumerate(test_items):
        test_paths.append(p)
        test_labels.append(1 if is_anom else 0)
        if is_anom:
            with Image.open(gt_p) as m_im:
                test_masks[i] = np.asarray(
                    m_im.convert("L").resize((out_size[1], out_size[0]), Image.Resampling.NEAREST)
                ) > 0

    return {
        "dataset": "kolektorsdd2",
        "category": "kolektorsdd2",
        "preprocessing": "full-frame",
        "build_paths": build_paths,
        "all_train_good_paths": train_good,
        "test_paths": test_paths,
        "test_labels": np.asarray(test_labels, dtype=np.int64),
        "test_masks": test_masks,
        "split_digest": sha256(
            json.dumps(
                {
                    "build": [p.name for p in build_paths],
                    "test": [p.name for p in test_paths],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
    }
