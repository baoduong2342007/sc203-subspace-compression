"""Stage 6 (Post-Blind Dev Mechanism & Ablation Study): SC203 v3 Subspace Geometry,
Exact 3-Term Signed Spectral Leakage, and Cross-Scale Budget Allocation on Dev-27.

Strictly additive runner:
- Imports locked helpers from `sc203_bplus` without modifying any locked core file.
- Writes exclusively to `<drive_out>/stage6_v3_geometry/` and checkpoints under
  `<drive_out>/checkpoints/stage6_v3_geom__*`.
- Never touches Stage 4 Blind holdouts or `stage4_lock_manifest.json`.

Modules executed in a single DINOv2-B/14 (blocks 5..8, 392+784) feature pass per class:
- M1: 2x2 DCT rotation ablation (`raw`, `dct_left`, `dct_right`, `dct_2d`) + matched FP32
      at `full`, `128 KiB`, `64 KiB` + deterministic `haar_left` control (`full`, `64 KiB`)
      + full-rank `top` vs `minor` INT4 quantization-asymmetry diagnostic + runtime algebraic
      verification of `left-only` vs `full 2D` inverse under `use_qr=True/False`.
- M2: Exact 3-term signed spectral leakage identity (Bessel-scaled build check + held-out
      test-normal second moment + covariance shift) + held-out pixel diagnostics
      (`normal p99 shift`, `defect-interior median shift`, `paired MAE`) + Dev-27 FP32
      truncation decomposition (`64 / 128 / 256 KiB`) + full eigenspectrum export.
- M3: Cross-scale budget allocation (`equal_50_50`, `fusion_40_60`, `rank_proportional`,
      `spectral_optimal`) and minor selection (`contiguous` vs `strided`) at `64 / 128 KiB`.
- Bootstrap & Exports: 10,000 paired image-cluster bootstrap (primary contrast:
      `2D-DCT` minus `1D-DCT-Left` at `64 KiB` and `full`), parity check vs locked Stage 1,
      Main Table, Main Figure (PNG+PDF), Supplement Table, and Markdown summary report.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    expected_mask_geometry,
    load_locked_manifest_split,
    validate_npz_mask_geometry,
)
from sc203_bplus.metrics import (
    ExtendedLocalization,
    evaluate_predictions,
    paired_image_bootstrap,
)
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    bytes_per_column,
    dct2_matrix,
    dequantize_int8_columns,
    encode_class_bank,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    quantize_int8_columns,
    quantize_pack_int4_columns,
    score_single_scale_tokens,
    select_basis,
    serialize_class_bank,
    unpack_dequant_int4_columns,
)

HAAR_SEED = 20306
FUSION_WEIGHTS = (0.4, 0.6)
VALID_ROTATIONS = (
    "fp32_matched",
    "int8",
    "int4_raw",
    "int4_dct_left",
    "int4_dct_right",
    "int4_dct_2d",
    "int4_haar_left",
)


# ---------------------------------------------------------------------------
# Pure Math & Geometry Helpers
# ---------------------------------------------------------------------------


def haar_orthogonal_matrix(
    dim: int,
    *,
    seed: int = HAAR_SEED,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic Mezzadri Haar-random orthogonal matrix O in R^{dim x dim} (0 B payload)."""
    if dim <= 0:
        return torch.empty((0, 0), device=device, dtype=dtype)
    rng = np.random.default_rng(int(seed) + int(dim) * 1009)
    g = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(g)
    d = np.diag(r)
    signs = np.where(d >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    return torch.as_tensor(q, device=device, dtype=dtype)


def selected_column_indices(
    spectrum: PCASpectrum,
    side_mode: str,
    *,
    max_cols: int | None = None,
    minor_strategy: str = "contiguous",
) -> tuple[str, np.ndarray, int]:
    """Return exact column indices matching `subspace_codec.select_basis`."""
    if side_mode == "top":
        chosen = "top"
    elif side_mode == "minor":
        chosen = "minor"
    elif side_mode == "adaptive":
        chosen = spectrum.adaptive_side
    else:
        raise ValueError(f"Invalid side_mode: {side_mode}")

    dim = spectrum.dim
    full_m = spectrum.k_top if chosen == "top" else spectrum.k_minor
    m = full_m if max_cols is None else min(full_m, max(0, int(max_cols)))
    if m == 0:
        return chosen, np.zeros((0,), dtype=np.int64), full_m
    if chosen == "top":
        return chosen, np.arange(0, m, dtype=np.int64), full_m
    if minor_strategy == "contiguous":
        return chosen, np.arange(dim - m, dim, dtype=np.int64), full_m
    if minor_strategy == "strided":
        if m == 1:
            return chosen, np.array([dim - 1], dtype=np.int64), full_m
        idx = torch.linspace(spectrum.k_top, dim - 1, m).round().long().cpu().numpy()
        return chosen, idx.astype(np.int64), full_m
    raise ValueError(f"Invalid minor_strategy: {minor_strategy}")


def principal_angle_spectrum(u_true: torch.Tensor, q_hat: torch.Tensor) -> dict[str, Any]:
    """Cancellation-free full principal angle sine spectrum in float64."""
    if u_true.shape[1] == 0 or q_hat.shape[1] == 0:
        sins = np.zeros((0,), dtype=np.float64)
        val = 0.0 if (u_true.shape[1] == 0 and q_hat.shape[1] == 0) else 1.0
        return {
            "sins": sins,
            "max_sin": val,
            "rms_sin": val,
            "median_sin": val,
            "mean_sin": val,
        }
    u, _ = torch.linalg.qr(u_true.to(device=q_hat.device, dtype=torch.float64), mode="reduced")
    q, _ = torch.linalg.qr(q_hat.to(dtype=torch.float64), mode="reduced")
    diff = q - u @ (u.T @ q)
    sv = torch.linalg.svdvals(diff).clamp(0.0, 1.0)
    sins_np = sv.detach().cpu().numpy().astype(np.float64)
    return {
        "sins": sins_np,
        "max_sin": float(np.max(sins_np)),
        "rms_sin": float(np.sqrt(np.mean(sins_np ** 2))),
        "median_sin": float(np.median(sins_np)),
        "mean_sin": float(np.mean(sins_np)),
    }


def basis_peak_to_l2(mat: torch.Tensor) -> tuple[float, float]:
    """Per-column peak-to-L2 ratio max_i |v_ij| / ||v_j||_2 before quantization."""
    if mat.shape[1] == 0:
        return 0.0, 0.0
    x = mat.float()
    norms = x.norm(dim=0).clamp_min(1e-12)
    ratios = x.abs().amax(dim=0) / norms
    return float(ratios.mean().item()), float(ratios.max().item())


def encode_decode_rotation_basis(
    u_true: torch.Tensor,
    mu_fp32: torch.Tensor,
    rotation_mode: str,
    device: torch.device,
    *,
    use_qr: bool = True,
    apply_right_inverse: bool = False,
    haar_mat: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Encode a fixed selected basis U_m (D, m) under `rotation_mode` and decode to GPU Q.

    IMPORTANT: U_m is already column-selected BEFORE any left/right transform is applied.
    """
    if rotation_mode not in VALID_ROTATIONS:
        raise ValueError(f"Unknown rotation_mode: {rotation_mode}")

    dim, m = int(u_true.shape[0]), int(u_true.shape[1])
    u_cpu = u_true.float().cpu().contiguous()

    if rotation_mode == "fp32_matched":
        mu_used = mu_fp32.to(device=device, dtype=torch.float32)
    else:
        # Match SC3B container: mu stored as FP16
        mu_used = mu_fp32.to(dtype=torch.float16).to(device=device, dtype=torch.float32)

    if m == 0:
        q_mat = torch.zeros((dim, 0), device=device, dtype=torch.float32)
        return {
            "Q": q_mat,
            "mu": mu_used,
            "peak_to_l2_mean": 0.0,
            "peak_to_l2_max": 0.0,
            "zero_frac": 0.0,
            "eff_rank": 0,
            "orthonorm_fro_err": 0.0,
            "angle": principal_angle_spectrum(u_cpu, q_mat),
        }

    # 1) Pre-quantization transform on the exact selected basis U_m
    if rotation_mode in ("fp32_matched", "int8", "int4_raw"):
        v_mat = u_cpu
    elif rotation_mode == "int4_dct_left":
        c_d = dct2_matrix(dim, dtype=torch.float32)
        v_mat = c_d @ u_cpu
    elif rotation_mode == "int4_dct_right":
        c_m = dct2_matrix(m, dtype=torch.float32)
        v_mat = u_cpu @ c_m.T
    elif rotation_mode == "int4_dct_2d":
        c_d = dct2_matrix(dim, dtype=torch.float32)
        c_m = dct2_matrix(m, dtype=torch.float32)
        v_mat = (c_d @ u_cpu) @ c_m.T
    elif rotation_mode == "int4_haar_left":
        o_d = haar_mat.cpu().float() if haar_mat is not None else haar_orthogonal_matrix(dim, dtype=torch.float32)
        v_mat = o_d @ u_cpu
    else:
        raise ValueError(f"Unhandled rotation_mode: {rotation_mode}")

    p2l2_mean, p2l2_max = basis_peak_to_l2(v_mat)

    # 2) Quantize & dequantize
    if rotation_mode == "fp32_matched":
        v_hat = v_mat.to(device=device, dtype=torch.float32)
        zero_frac = 0.0
    elif rotation_mode == "int8":
        q_arr, sc_arr = quantize_int8_columns(v_mat)
        zero_frac = float(np.mean(q_arr == 0))
        v_hat = dequantize_int8_columns(q_arr, sc_arr, device)
    else:
        packed, sc_arr = quantize_pack_int4_columns(v_mat)
        # Count exact zeros in the dim*m active nibbles (nibble 8 == signed 0)
        low_z = ((packed & 0x0F).astype(np.int16) - 8) == 0
        high_z = (((packed >> 4) & 0x0F).astype(np.int16) - 8) == 0
        inter = np.empty((packed.shape[0] * 2, m), dtype=bool)
        inter[0::2, :] = low_z
        inter[1::2, :] = high_z
        zero_frac = float(np.mean(inter[:dim, :]))
        v_hat = unpack_dequant_int4_columns(packed, sc_arr, dim, device)

    # 3) Undo left transform (and optionally right transform for algebraic verification)
    if rotation_mode in ("fp32_matched", "int8", "int4_raw"):
        u_hat = v_hat
    elif rotation_mode == "int4_dct_left":
        c_d_dev = dct2_matrix(dim, device=device, dtype=torch.float32)
        u_hat = c_d_dev.T @ v_hat
    elif rotation_mode == "int4_dct_right":
        if apply_right_inverse:
            c_m_dev = dct2_matrix(m, device=device, dtype=torch.float32)
            u_hat = v_hat @ c_m_dev
        else:
            u_hat = v_hat
    elif rotation_mode == "int4_dct_2d":
        c_d_dev = dct2_matrix(dim, device=device, dtype=torch.float32)
        u_hat = c_d_dev.T @ v_hat
        if apply_right_inverse:
            c_m_dev = dct2_matrix(m, device=device, dtype=torch.float32)
            u_hat = u_hat @ c_m_dev
    elif rotation_mode == "int4_haar_left":
        o_d_dev = (
            haar_mat.to(device=device, dtype=torch.float32)
            if haar_mat is not None
            else haar_orthogonal_matrix(dim, device=device, dtype=torch.float32)
        )
        u_hat = o_d_dev.T @ v_hat
    else:
        raise ValueError(f"Unhandled rotation_mode: {rotation_mode}")

    # 4) Load-time reduced QR
    if use_qr and rotation_mode != "fp32_matched":
        q_mat, r_mat = torch.linalg.qr(u_hat, mode="reduced")
        diag_r = torch.diagonal(r_mat).abs()
        tol = max(dim, m) * torch.finfo(torch.float32).eps * float(diag_r.max().item() if diag_r.numel() else 1.0)
        eff_rank = int((diag_r > tol).sum().item())
    else:
        q_mat = u_hat
        eff_rank = int(torch.linalg.matrix_rank(q_mat).item())

    gram = q_mat.T @ q_mat
    eye = torch.eye(m, device=device, dtype=torch.float32)
    ortho_err = float(torch.linalg.norm(gram - eye, ord="fro").item())
    angle = principal_angle_spectrum(u_cpu, q_mat)

    return {
        "Q": q_mat,
        "mu": mu_used,
        "peak_to_l2_mean": p2l2_mean,
        "peak_to_l2_max": p2l2_max,
        "zero_frac": zero_frac,
        "eff_rank": eff_rank,
        "orthonorm_fro_err": ortho_err,
        "angle": angle,
    }


def score_heads_multiscale(
    tokens_per_scale: list[torch.Tensor],
    heads: list[dict[str, Any]],
    device: torch.device,
    *,
    weights: tuple[float, ...] = FUSION_WEIGHTS,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
    return_raw_maps: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Score multi-scale tokens with explicit head dicts, matching `score_multiscale_bank`."""
    fused = None
    raw_maps: list[torch.Tensor] = []
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        raw_map = score_single_scale_tokens(tok, head, device, batch_size=batch_size)
        if return_raw_maps:
            raw_maps.append(raw_map)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    scores = mtop1p_score(fused, frac=0.01)
    if return_raw_maps:
        return scores, fused, raw_maps
    return scores, fused


def verify_left_vs_full_inverse_identity(
    u_true: torch.Tensor,
    mu_fp32: torch.Tensor,
    sample_tokens: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Runtime check of algebraic identity: left-only inverse == full 2D inverse (QR on & off)."""
    out: dict[str, Any] = {}
    for use_qr in (True, False):
        dec_left = encode_decode_rotation_basis(
            u_true, mu_fp32, "int4_dct_2d", device, use_qr=use_qr, apply_right_inverse=False
        )
        dec_full = encode_decode_rotation_basis(
            u_true, mu_fp32, "int4_dct_2d", device, use_qr=use_qr, apply_right_inverse=True
        )
        h_left = {"mu": dec_left["mu"], "Q": dec_left["Q"], "side": "minor", "dim": u_true.shape[0], "m": u_true.shape[1]}
        h_full = {"mu": dec_full["mu"], "Q": dec_full["Q"], "side": "minor", "dim": u_true.shape[0], "m": u_true.shape[1]}
        m_left = score_single_scale_tokens(sample_tokens, h_left, device)
        m_full = score_single_scale_tokens(sample_tokens, h_full, device)
        max_abs = float((m_left - m_full).abs().max().item())
        rel_max = float(max_abs / max(float(m_left.abs().max().item()), 1e-8))
        tag = "qr_on" if use_qr else "qr_off"
        out[tag] = {
            "max_abs_score_diff": max_abs,
            "max_rel_score_diff": rel_max,
            "rank_left": dec_left["eff_rank"],
            "rank_full": dec_full["eff_rank"],
        }
        if rel_max > 1e-3:
            raise AssertionError(
                f"Left-only vs full 2D inverse identity violated ({tag}): rel_max={rel_max:.3e}, max_abs={max_abs:.3e}"
            )
    return out


# ---------------------------------------------------------------------------
# Exact 3-Term Signed Spectral Leakage & Held-out Pixel Diagnostics (M2)
# ---------------------------------------------------------------------------


def compute_second_moment_about_mu(
    tokens: torch.Tensor,
    mu_ref: torch.Tensor,
    device: torch.device,
    *,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """Compute exact M_z = (1/n) sum_a (x_a - mu_ref)(x_a - mu_ref)^T in float64."""
    flat = tokens.reshape(-1, tokens.shape[-1])
    n_tok, dim = int(flat.shape[0]), int(flat.shape[1])
    if n_tok == 0:
        return torch.zeros((dim, dim), dtype=torch.float64, device=device)
    mu_d = mu_ref.to(device=device, dtype=torch.float64)
    acc = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    for start in range(0, n_tok, chunk_size):
        z = flat[start : start + chunk_size].to(device=device, dtype=torch.float64) - mu_d
        acc += z.T @ z
    return acc / float(n_tok)


def compute_signed_spectral_leakage(
    spectrum: PCASpectrum,
    retained_indices: np.ndarray,
    q_mat: torch.Tensor,
    m_build: torch.Tensor,
    m_test_normal: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    r"""Exact 3-term signed spectral leakage identity in float64.

    With S = retained_indices (subset of minor indices M = [k_top, D-1]),
    P_S = U_S U_S^T, H = Q Q^T - P_S, and Bessel-scaled build eigenvalues
    lambda_tilde = ((n-1)/n) * evals:

      build_pred_delta = sum_{i < k_top} lambda_tilde_i ||Q^T u_i||^2          (top_leak >= 0)
                       + sum_{i in M \ S} lambda_tilde_i ||Q^T u_i||^2        (omitted_minor_leak >= 0)
                       - sum_{j in S} lambda_tilde_j (1 - ||Q^T u_j||^2)      (retained_minor_loss <= 0)
                       == tr(H M_build)

      test_normal_mean_delta = tr(H M_test_normal)
      cov_shift_term         = tr(H (M_test_normal - M_build))
    """
    dim = spectrum.dim
    k_top = spectrum.k_top
    u_all = spectrum.evecs.to(device=device, dtype=torch.float64)  # (D, D)
    evals_bessel = spectrum.evals.to(device=device, dtype=torch.float64) * (
        max(spectrum.n_tokens - 1, 1) / float(spectrum.n_tokens)
    )
    q_d = q_mat.to(device=device, dtype=torch.float64)

    # ||Q^T u_i||^2 for all i = 0..D-1
    if q_d.shape[1] > 0:
        proj_sq = (q_d.T @ u_all).square().sum(dim=0)  # (D,)
        p_q = q_d @ q_d.T
    else:
        proj_sq = torch.zeros(dim, device=device, dtype=torch.float64)
        p_q = torch.zeros((dim, dim), device=device, dtype=torch.float64)

    retained_mask = np.zeros(dim, dtype=bool)
    if len(retained_indices) > 0:
        retained_mask[retained_indices] = True
    top_mask = np.zeros(dim, dtype=bool)
    top_mask[:k_top] = True
    omitted_minor_mask = (~top_mask) & (~retained_mask)

    top_t = torch.as_tensor(top_mask, device=device)
    omit_t = torch.as_tensor(omitted_minor_mask, device=device)
    ret_t = torch.as_tensor(retained_mask, device=device)

    top_leak = float((evals_bessel[top_t] * proj_sq[top_t]).sum().item())
    omitted_minor_leak = float((evals_bessel[omit_t] * proj_sq[omit_t]).sum().item())
    retained_minor_loss = -float((evals_bessel[ret_t] * (1.0 - proj_sq[ret_t])).sum().item())
    build_pred_delta = top_leak + omitted_minor_leak + retained_minor_loss

    u_s = u_all[:, ret_t]
    p_s = u_s @ u_s.T if u_s.shape[1] > 0 else torch.zeros((dim, dim), device=device, dtype=torch.float64)
    h_mat = p_q - p_s

    build_tr_delta = float((h_mat * m_build).sum().item())
    test_normal_mean_delta = float((h_mat * m_test_normal).sum().item())
    cov_shift_term = float((h_mat * (m_test_normal - m_build)).sum().item())
    base_build_energy = float(evals_bessel[ret_t].sum().item())

    return {
        "build_base_energy": base_build_energy,
        "build_top_leakage": top_leak,
        "build_omitted_minor_leakage": omitted_minor_leak,
        "build_retained_minor_loss": retained_minor_loss,
        "build_pred_delta": build_pred_delta,
        "build_tr_delta": build_tr_delta,
        "build_identity_residual": abs(build_pred_delta - build_tr_delta),
        "test_normal_mean_delta": test_normal_mean_delta,
        "cov_shift_term": cov_shift_term,
    }


def build_defect_interior_masks(masks: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Erode defect masks by 1 px (3x3) to exclude boundary-mixed patches, with tiny-defect fallback."""
    m_bool = np.asarray(masks, dtype=bool)
    lbl = np.asarray(labels, dtype=np.int64)
    m_t = torch.from_numpy(m_bool.astype(np.float32)).unsqueeze(1)
    # 3x3 binary erosion: pixel stays 1 iff all 9 neighbors are 1
    eroded = (-F.max_pool2d(-m_t, kernel_size=3, stride=1, padding=1)).squeeze(1).numpy() > 0.5

    interior = np.zeros_like(m_bool, dtype=bool)
    n_def_valid = 0
    n_fallback = 0
    for i in range(len(lbl)):
        if lbl[i] != 1 or not m_bool[i].any():
            continue
        n_def_valid += 1
        if eroded[i].any():
            interior[i] = eroded[i]
        else:
            interior[i] = m_bool[i]
            n_fallback += 1
    return interior, n_def_valid, n_fallback


def heldout_pixel_shift_diagnostics(
    map_q: np.ndarray,
    map_ref: np.ndarray,
    labels: np.ndarray,
    defect_interior_masks: np.ndarray,
) -> dict[str, float]:
    """Compute held-out normal p99 shift, defect-interior median shift, and paired MAE."""
    norm_sel = np.asarray(labels, dtype=np.int64) == 0
    q_norm = map_q[norm_sel].astype(np.float64).ravel()
    r_norm = map_ref[norm_sel].astype(np.float64).ravel()

    norm_p99_ref = float(np.quantile(r_norm, 0.99)) if r_norm.size else 0.0
    norm_p99_q = float(np.quantile(q_norm, 0.99)) if q_norm.size else 0.0
    norm_p99_shift = norm_p99_q - norm_p99_ref
    mae_norm = float(np.mean(np.abs(q_norm - r_norm))) if r_norm.size else 0.0

    q_def = map_q[defect_interior_masks].astype(np.float64).ravel()
    r_def = map_ref[defect_interior_masks].astype(np.float64).ravel()
    def_med_ref = float(np.median(r_def)) if r_def.size else 0.0
    def_med_q = float(np.median(q_def)) if q_def.size else 0.0
    def_med_shift = def_med_q - def_med_ref
    mae_def = float(np.mean(np.abs(q_def - r_def))) if r_def.size else 0.0

    return {
        "normal_p99_ref": norm_p99_ref,
        "normal_p99_q": norm_p99_q,
        "normal_p99_shift": norm_p99_shift,
        "defect_interior_med_ref": def_med_ref,
        "defect_interior_med_q": def_med_q,
        "defect_interior_med_shift": def_med_shift,
        "paired_mae_normal": mae_norm,
        "paired_mae_defect": mae_def,
    }


# ---------------------------------------------------------------------------
# Exact Serialized-Byte Cross-Scale Allocators (M3)
# ---------------------------------------------------------------------------


def exact_serialized_bytes_for_caps(
    spectra: list[PCASpectrum],
    caps: list[int],
    *,
    codec: str = "int4_dct",
    side_mode: str = "adaptive",
    minor_strategy: str = "contiguous",
    alloc_label: str = "custom",
) -> int:
    """Measure exact SC3B raw serialized byte length for a candidate `(r_392, r_784)` pair."""
    scale_metas = []
    ordered = []
    for sp, cap in zip(spectra, caps, strict=True):
        chosen, u_true, full_m = select_basis(sp, side_mode, max_cols=cap, minor_strategy=minor_strategy)
        dim, m = int(u_true.shape[0]), int(u_true.shape[1])
        mu_fp16 = np.zeros((dim,), dtype=np.float16)
        arrs: dict[str, np.ndarray] = {"mu": mu_fp16}
        if codec == "fp16":
            arrs["basis"] = np.zeros((dim, m), dtype=np.float16)
        elif codec == "int8":
            arrs["basis"] = np.zeros((dim, m), dtype=np.int8)
            arrs["scales"] = np.zeros((m,), dtype=np.float16)
        elif codec in ("int4_raw", "int4_dct"):
            arrs["basis"] = np.zeros(((dim + 1) // 2, m), dtype=np.uint8)
            arrs["scales"] = np.zeros((m,), dtype=np.float16)
        else:
            raise ValueError(f"Unknown codec: {codec}")
        scale_metas.append({
            "dim": dim,
            "m": m,
            "full_m": full_m,
            "k_top": sp.k_top,
            "side": chosen,
            "codec": codec,
            "arrays": {k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)} for k, a in arrs.items()},
        })
        for k in sorted(arrs.keys()):
            ordered.append(arrs[k])
    header = {
        "v": 1,
        "side_mode": side_mode,
        "codec": codec,
        "use_qr": True,
        "minor_strategy": minor_strategy,
        "alloc": alloc_label,
        "sw": list(FUSION_WEIGHTS),
        "scales": scale_metas,
        "extra_arrays": {},
    }
    return len(serialize_class_bank(header, ordered))


def allocate_weighted_caps(
    spectra: list[PCASpectrum],
    budget_bytes: int,
    weights: tuple[float, float],
    *,
    codec: str = "int4_dct",
    minor_strategy: str = "contiguous",
    alloc_label: str = "fusion_40_60",
) -> tuple[list[int], int]:
    """Allocate `(r_392, r_784)` with fixed weight split and strict `raw_bytes <= budget_bytes`."""
    full_ranks = [sp.k_minor if sp.adaptive_side == "minor" else sp.k_top for sp in spectra]
    overhead = exact_serialized_bytes_for_caps(
        spectra, [0, 0], codec=codec, minor_strategy=minor_strategy, alloc_label=alloc_label
    ) + 32
    rem = max(0, budget_bytes - overhead)
    bpc = [bytes_per_column(sp.dim, codec) for sp in spectra]
    caps = [
        min(fr, max(0, int(math.floor(rem * w)) // b))
        for fr, w, b in zip(full_ranks, weights, bpc, strict=True)
    ]
    # Reclaim unused budget if one scale saturated its full_rank
    while True:
        cur_bytes = exact_serialized_bytes_for_caps(
            spectra, caps, codec=codec, minor_strategy=minor_strategy, alloc_label=alloc_label
        )
        added = False
        # Try adding to scale with higher weight first (784 then 392)
        for idx in sorted(range(len(caps)), key=lambda i: (-weights[i], -i)):
            if caps[idx] < full_ranks[idx]:
                cand = list(caps)
                cand[idx] += 1
                if (
                    exact_serialized_bytes_for_caps(
                        spectra, cand, codec=codec, minor_strategy=minor_strategy, alloc_label=alloc_label
                    )
                    <= budget_bytes
                ):
                    caps = cand
                    added = True
                    break
        if not added:
            break
    # Strictly enforce budget cap down to the exact byte
    raw_bytes = exact_serialized_bytes_for_caps(
        spectra, caps, codec=codec, minor_strategy=minor_strategy, alloc_label=alloc_label
    )
    while raw_bytes > budget_bytes and any(c > 0 for c in caps):
        idx = int(np.argmax(caps))
        caps[idx] -= 1
        raw_bytes = exact_serialized_bytes_for_caps(
            spectra, caps, codec=codec, minor_strategy=minor_strategy, alloc_label=alloc_label
        )
    return caps, raw_bytes


def allocate_spectral_optimal_caps(
    spectra: list[PCASpectrum],
    budget_bytes: int,
    *,
    codec: str = "int4_dct",
    minor_strategy: str = "contiguous",
    fusion_weights: tuple[float, float] = FUSION_WEIGHTS,
) -> dict[str, Any]:
    r"""Enumerate all feasible integer `(r_392, r_784)` pairs under exact serialized byte cap
    to minimize build-normal expected omitted minor energy:

        J(r_0, r_1) = a_0 * sum_{i in M_0 \ S_0(r_0)} lambda_{0,i}
                    + a_1 * sum_{i in M_1 \ S_1(r_1)} lambda_{1,i}

    Deterministic tie-breaker: `(round(J, 12), -r_784, -r_392)`.
    """
    assert len(spectra) == 2, "spectral_optimal expects 2 scales (392, 784)"
    full_ranks = [sp.k_minor for sp in spectra]
    bpc0 = bytes_per_column(spectra[0].dim, codec)
    bpc1 = bytes_per_column(spectra[1].dim, codec)
    overhead0 = exact_serialized_bytes_for_caps(
        spectra, [0, 0], codec=codec, minor_strategy=minor_strategy, alloc_label="spectral_optimal"
    )
    rem_upper = max(0, budget_bytes - overhead0)

    # Precompute omitted minor eigenvalue energy table for every r in 0..full_m
    omitted_energy: list[np.ndarray] = []
    for sp in spectra:
        ev = sp.evals.detach().cpu().numpy().astype(np.float64)
        minor_all = np.arange(sp.k_top, sp.dim, dtype=np.int64)
        total_minor_ev = float(ev[minor_all].sum())
        tbl = np.zeros(sp.k_minor + 1, dtype=np.float64)
        for r in range(sp.k_minor + 1):
            _, idx, _ = selected_column_indices(sp, "minor", max_cols=r, minor_strategy=minor_strategy)
            tbl[r] = max(0.0, total_minor_ev - float(ev[idx].sum()))
        omitted_energy.append(tbl)

    best_key: tuple[float, int, int] | None = None
    best_caps = [0, 0]
    best_bytes = overhead0
    best_obj = float("inf")

    max_r0 = min(full_ranks[0], rem_upper // bpc0)
    for r0 in range(max_r0 + 1):
        rem1 = rem_upper - r0 * bpc0
        if rem1 < 0:
            break
        r1 = min(full_ranks[1], rem1 // bpc1)
        # Adjust r1 for exact JSON header byte count (at most +/- 1 column)
        while r1 < full_ranks[1]:
            b_try = exact_serialized_bytes_for_caps(
                spectra, [r0, r1 + 1], codec=codec, minor_strategy=minor_strategy, alloc_label="spectral_optimal"
            )
            if b_try <= budget_bytes:
                r1 += 1
            else:
                break
        b_cur = exact_serialized_bytes_for_caps(
            spectra, [r0, r1], codec=codec, minor_strategy=minor_strategy, alloc_label="spectral_optimal"
        )
        while b_cur > budget_bytes and r1 > 0:
            r1 -= 1
            b_cur = exact_serialized_bytes_for_caps(
                spectra, [r0, r1], codec=codec, minor_strategy=minor_strategy, alloc_label="spectral_optimal"
            )
        if b_cur > budget_bytes:
            continue
        obj = float(fusion_weights[0] * omitted_energy[0][r0] + fusion_weights[1] * omitted_energy[1][r1])
        key = (round(obj, 12), -r1, -r0)
        if best_key is None or key < best_key:
            best_key = key
            best_caps = [int(r0), int(r1)]
            best_bytes = int(b_cur)
            best_obj = obj

    return {
        "caps": best_caps,
        "raw_bytes": best_bytes,
        "objective_omitted_energy": best_obj,
        "saturated_392": best_caps[0] >= full_ranks[0],
        "saturated_784": best_caps[1] >= full_ranks[1],
    }


# ---------------------------------------------------------------------------
# Per-Category Processing (1-Pass Feature Extraction -> M1 + M2 + M3)
# ---------------------------------------------------------------------------


def process_category_stage6(
    dataset: str,
    category: str,
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    encoder: torch.nn.Module,
    device: torch.device,
    ckpt: AtomicDriveCheckpoint,
    *,
    haar_768: torch.Tensor,
    run_inverse_check: bool = False,
) -> dict[str, Any]:
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    unit_id = f"stage6_v3_geom/{dataset}__{category}"
    key_spec = {
        "ds": dataset,
        "cat": category,
        "pp": pp,
        "mask_geom": expected_mask_geometry(dataset),
        "haar_seed": HAAR_SEED,
        "v": 1,
    }
    maps_dir = out_dir / "maps_cache"
    maps_npz_path = maps_dir / f"{dataset}__{category}_maps.npz"
    spec_dir = out_dir / "spectra_cache"
    spec_npz_path = spec_dir / f"{dataset}__{category}_spectra.npz"

    cached = ckpt.load(unit_id, key_spec)
    if cached is not None and maps_npz_path.is_file() and spec_npz_path.is_file():
        with np.load(maps_npz_path, allow_pickle=False) as z_chk:
            validate_npz_mask_geometry(z_chk, dataset, maps_npz_path)
        print(f"[SKIP DONE] {dataset}/{category}", flush=True)
        return cached

    t0 = time.perf_counter()
    sp_data = load_locked_manifest_split(manifests_dir / dataset / f"{category}.json", datasets_dir / dataset, preprocessing=pp)
    build_paths = sp_data["splits"]["build"]["paths"]
    test_paths = sp_data["splits"]["test"]["paths"]
    labels = sp_data["labels"]
    masks = sp_data["masks"]
    valid_loc = sp_data["valid_loc"]
    norm_img_mask = labels == 0

    print(f"\n>>> [STAGE 6] {dataset}/{category} (build={len(build_paths)}, test={len(test_paths)})", flush=True)
    tmp_mm = Path("/content/tmp_stage6_mm") / f"{dataset}__{category}"
    if tmp_mm.exists():
        shutil.rmtree(tmp_mm, ignore_errors=True)
    tmp_mm.mkdir(parents=True, exist_ok=True)

    t_ext0 = time.perf_counter()
    from sc203_bplus.features import extract_single_pass_features

    bf = extract_single_pass_features(build_paths, encoder, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
    tf = extract_single_pass_features(test_paths, encoder, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "test")
    ext_sec = time.perf_counter() - t_ext0
    print(f"    1-pass extraction done in {ext_sec:.1f}s", flush=True)

    b_toks = [bf["sub_392"], bf["sub_784"]]
    t_toks = [tf["sub_392"], tf["sub_784"]]
    spectra = [fit_pca_spectrum(b_toks[0], device=device), fit_pca_spectrum(b_toks[1], device=device)]
    print(
        f"    PCA k_top(0.99): 392={spectra[0].k_top}/{spectra[0].dim} ({spectra[0].adaptive_side}), "
        f"784={spectra[1].k_top}/{spectra[1].dim} ({spectra[1].adaptive_side})",
        flush=True,
    )

    # Precompute exact second moments M_build and M_test_normal (about build mean) once per scale
    m_build_scales = [
        compute_second_moment_about_mu(b_toks[s], spectra[s].mu, device)
        for s in range(2)
    ]
    t_norm_toks = [t_toks[s][norm_img_mask] for s in range(2)]
    m_test_norm_scales = [
        compute_second_moment_about_mu(t_norm_toks[s], spectra[s].mu, device)
        for s in range(2)
    ]

    ev224 = ExtendedLocalization(masks[valid_loc] if not valid_loc.all() else masks).on_device(device)
    defect_interior, n_def_valid, n_erosion_fallback = build_defect_interior_masks(masks, labels)

    # Optional runtime algebraic identity check: left-only inverse == full 2D inverse (QR on & off)
    inverse_identity_audit = None
    if run_inverse_check:
        _, u_chk, _ = select_basis(spectra[0], "adaptive", max_cols=None, minor_strategy="contiguous")
        sample_tok = t_toks[0][: min(4, len(test_paths))]
        inverse_identity_audit = verify_left_vs_full_inverse_identity(u_chk, spectra[0].mu, sample_tok, device)
        print(
            f"    [IDENTITY OK] left-only vs full 2D inverse: "
            f"qr_on rel={inverse_identity_audit['qr_on']['max_rel_score_diff']:.2e}, "
            f"qr_off rel={inverse_identity_audit['qr_off']['max_rel_score_diff']:.2e}",
            flush=True,
        )

    saved_maps: dict[str, np.ndarray] = {
        "labels": labels.astype(np.int8),
        "masks": masks.astype(np.uint8),
        "valid_loc": valid_loc.astype(np.uint8),
        "mask_geometry": np.asarray(expected_mask_geometry(dataset)),
    }
    angle_spectra_archive: dict[str, np.ndarray] = {
        "evals_392": spectra[0].evals.numpy().astype(np.float64),
        "evals_784": spectra[1].evals.numpy().astype(np.float64),
        "k_top": np.array([spectra[0].k_top, spectra[1].k_top], dtype=np.int64),
    }

    # ------------------------------------------------------------------
    # M1 + M2: 2x2 DCT Rotation Ablation + Haar-Left + Spectral Leakage
    # ------------------------------------------------------------------
    m1_rows: list[dict[str, Any]] = []
    m2_leak_rows: list[dict[str, Any]] = []

    budget_specs = [
        ("full", None),
        ("128k", 128 * 1024),
        ("64k", 64 * 1024),
    ]

    for b_label, b_bytes in budget_specs:
        # Lock exact caps & serialized byte parity using subspace_codec.encode_class_bank
        ref_cfg = SubspaceCodecConfig(
            side_mode="adaptive",
            codec="int4_dct",
            minor_strategy="contiguous",
            use_qr=True,
            budget_bytes=b_bytes,
            allocation_mode="equal",
        )
        ref_enc = encode_class_bank(spectra, ref_cfg)
        caps = ref_enc["cols_per_scale"]
        ref_raw_bytes = int(ref_enc["raw_bytes"])

        # Exact column indices & true bases U_m selected BEFORE any rotation
        sides_s, idxs_s, u_trues_s = [], [], []
        for s in range(2):
            sd, ix, _ = selected_column_indices(spectra[s], "adaptive", max_cols=caps[s], minor_strategy="contiguous")
            sides_s.append(sd)
            idxs_s.append(ix)
            u_trues_s.append(spectra[s].evecs[:, ix].contiguous())

        if b_label in ("full", "64k"):
            rot_arms = [
                "fp32_matched",
                "int4_raw",
                "int4_dct_left",
                "int4_dct_right",
                "int4_dct_2d",
                "int4_haar_left",
            ]
            if b_label == "full":
                rot_arms.append("int8")  # Reference B+ full row for leakage & table comparison
        else:
            rot_arms = [
                "fp32_matched",
                "int4_raw",
                "int4_dct_left",
                "int4_dct_right",
                "int4_dct_2d",
            ]

        ref_fused_np: np.ndarray | None = None
        ref_raw_norm_means: list[float] = []

        for arm in rot_arms:
            decs = []
            heads = []
            for s in range(2):
                dec = encode_decode_rotation_basis(
                    u_trues_s[s],
                    spectra[s].mu,
                    arm,
                    device,
                    use_qr=True,
                    haar_mat=haar_768 if arm == "int4_haar_left" else None,
                )
                decs.append(dec)
                heads.append({
                    "mu": dec["mu"],
                    "Q": dec["Q"],
                    "side": sides_s[s],
                    "dim": spectra[s].dim,
                    "m": int(caps[s]),
                })

            need_raw = b_label in ("full", "64k")
            if need_raw:
                sc, mp, raw_maps = score_heads_multiscale(t_toks, heads, device, return_raw_maps=True)
            else:
                sc, mp = score_heads_multiscale(t_toks, heads, device, return_raw_maps=False)
                raw_maps = []

            met = evaluate_predictions(labels, masks, sc, mp, device, evaluator=ev224)
            mp_np = mp.detach().cpu().numpy().astype(np.float32)

            if arm == "fp32_matched":
                ref_fused_np = mp_np
                if need_raw:
                    ref_raw_norm_means = [
                        float(raw_maps[s][norm_img_mask].to(dtype=torch.float64).mean().item())
                        for s in range(2)
                    ]

            # Realized raw bytes: exact SC3B bytes for INT4 arms (identical across all 4-bit rotations),
            # exact INT8 SC3B bytes for int8, exact FP32 basis bytes for fp32_matched
            if arm == "fp32_matched":
                arm_raw_bytes = sum((spectra[s].dim * caps[s] + spectra[s].dim) * 4 for s in range(2))
            elif arm == "int8":
                enc_i8 = encode_class_bank(spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=b_bytes))
                arm_raw_bytes = int(enc_i8["raw_bytes"])
            else:
                arm_raw_bytes = ref_raw_bytes

            # Held-out pixel shift diagnostics vs fp32_matched
            pix_diag = (
                heldout_pixel_shift_diagnostics(mp_np, ref_fused_np, labels, defect_interior)
                if ref_fused_np is not None
                else {}
            )

            m1_rows.append({
                "dataset": dataset,
                "category": category,
                "budget": b_label,
                "arm": arm,
                "cols_392": int(caps[0]),
                "cols_784": int(caps[1]),
                "raw_bytes": arm_raw_bytes,
                "raw_kib": arm_raw_bytes / 1024.0,
                "peak_to_l2_mean_392": decs[0]["peak_to_l2_mean"],
                "peak_to_l2_mean_784": decs[1]["peak_to_l2_mean"],
                "peak_to_l2_max": max(decs[0]["peak_to_l2_max"], decs[1]["peak_to_l2_max"]),
                "zero_frac_mean": 0.5 * (decs[0]["zero_frac"] + decs[1]["zero_frac"]),
                "rms_sin_392": decs[0]["angle"]["rms_sin"],
                "rms_sin_784": decs[1]["angle"]["rms_sin"],
                "rms_sin_mean": 0.5 * (decs[0]["angle"]["rms_sin"] + decs[1]["angle"]["rms_sin"]),
                "max_sin_392": decs[0]["angle"]["max_sin"],
                "max_sin_784": decs[1]["angle"]["max_sin"],
                "max_sin": max(decs[0]["angle"]["max_sin"], decs[1]["angle"]["max_sin"]),
                "orthonorm_fro_max": max(decs[0]["orthonorm_fro_err"], decs[1]["orthonorm_fro_err"]),
                "eff_rank_deficient": int(decs[0]["eff_rank"] < caps[0] or decs[1]["eff_rank"] < caps[1]),
                "aupro_05_pct": 100.0 * float(met["aupro_05"]),
                "aupro_30_pct": 100.0 * float(met["aupro_30"]),
                "pixel_ap_pct": 100.0 * float(met["pixel_ap"]),
                "image_auroc_pct": 100.0 * float(met["image_auroc"]),
                "normal_p99_shift": pix_diag.get("normal_p99_shift", 0.0),
                "defect_interior_med_shift": pix_diag.get("defect_interior_med_shift", 0.0),
                "paired_mae_normal": pix_diag.get("paired_mae_normal", 0.0),
                "paired_mae_defect": pix_diag.get("paired_mae_defect", 0.0),
                "n_def_valid": n_def_valid,
                "n_erosion_fallback": n_erosion_fallback,
            })

            # Save maps needed for 10k paired bootstrap
            if b_label in ("full", "64k") and arm != "int8":
                saved_maps[f"m1_{b_label}__{arm}"] = mp_np.astype(np.float16)

            # Archive angle spectrum & compute exact 3-term signed spectral leakage at full & 64k
            if need_raw and arm != "fp32_matched":
                for s, s_lbl in enumerate(("392", "784")):
                    angle_spectra_archive[f"sin_{b_label}_{arm}_{s_lbl}"] = decs[s]["angle"]["sins"].astype(np.float32)
                    lk = compute_signed_spectral_leakage(
                        spectra[s],
                        idxs_s[s],
                        decs[s]["Q"],
                        m_build_scales[s],
                        m_test_norm_scales[s],
                        device,
                    )
                    emp_test_norm_mean = float(raw_maps[s][norm_img_mask].to(dtype=torch.float64).mean().item())
                    emp_test_norm_delta = emp_test_norm_mean - ref_raw_norm_means[s]
                    m2_leak_rows.append({
                        "dataset": dataset,
                        "category": category,
                        "budget": b_label,
                        "arm": arm,
                        "scale": int(s_lbl),
                        "m": int(caps[s]),
                        "full_m": int(spectra[s].k_minor),
                        "rms_sin": decs[s]["angle"]["rms_sin"],
                        "max_sin": decs[s]["angle"]["max_sin"],
                        **lk,
                        "emp_test_normal_mean_delta_fp16mu": emp_test_norm_delta,
                    })

    # ------------------------------------------------------------------
    # M1-ext: Full-Rank Top vs Minor INT4 Quantization Asymmetry Diagnostic
    # ------------------------------------------------------------------
    top_vs_minor_rows: list[dict[str, Any]] = []
    # Assert FP32 top == FP32 minor exact patch-score equality first
    fp32_pair_maps: dict[str, torch.Tensor] = {}
    for side_choice in ("top", "minor"):
        heads_fp = []
        for s in range(2):
            sd, ix, _ = selected_column_indices(spectra[s], side_choice, max_cols=None)
            u_s = spectra[s].evecs[:, ix].contiguous().to(device=device, dtype=torch.float32)
            heads_fp.append({"mu": spectra[s].mu.to(device=device), "Q": u_s, "side": sd, "dim": spectra[s].dim, "m": len(ix)})
        sc_fp, mp_fp = score_heads_multiscale(t_toks, heads_fp, device)
        fp32_pair_maps[side_choice] = mp_fp
        met_fp = evaluate_predictions(labels, masks, sc_fp, mp_fp, device, evaluator=ev224)
        top_vs_minor_rows.append({
            "dataset": dataset,
            "category": category,
            "side": side_choice,
            "arm": "fp32_full",
            "cols_392": int(spectra[0].k_top if side_choice == "top" else spectra[0].k_minor),
            "cols_784": int(spectra[1].k_top if side_choice == "top" else spectra[1].k_minor),
            "raw_kib": sum((spectra[s].dim * (spectra[s].k_top if side_choice == "top" else spectra[s].k_minor) + spectra[s].dim) * 4 for s in range(2)) / 1024.0,
            "rms_sin_mean": 0.0,
            "max_sin": 0.0,
            "aupro_05_pct": 100.0 * float(met_fp["aupro_05"]),
            "pixel_ap_pct": 100.0 * float(met_fp["pixel_ap"]),
            "image_auroc_pct": 100.0 * float(met_fp["image_auroc"]),
            "paired_mae_vs_fp32": 0.0,
        })

    fp32_duality_max_diff = float((fp32_pair_maps["top"] - fp32_pair_maps["minor"]).abs().max().item())
    fp32_ref_np = fp32_pair_maps["minor"].detach().cpu().numpy().astype(np.float32)
    for side_choice in ("top", "minor"):
        for rot in ("int4_raw", "int4_dct_2d"):
            codec_str = "int4_raw" if rot == "int4_raw" else "int4_dct"
            enc_s = encode_class_bank(spectra, SubspaceCodecConfig(side_mode=side_choice, codec=codec_str, budget_bytes=None))
            decs_s, heads_s = [], []
            for s in range(2):
                sd, ix, _ = selected_column_indices(spectra[s], side_choice, max_cols=None)
                dec = encode_decode_rotation_basis(spectra[s].evecs[:, ix].contiguous(), spectra[s].mu, rot, device, use_qr=True)
                decs_s.append(dec)
                heads_s.append({"mu": dec["mu"], "Q": dec["Q"], "side": sd, "dim": spectra[s].dim, "m": len(ix)})
            sc_s, mp_s = score_heads_multiscale(t_toks, heads_s, device)
            met_s = evaluate_predictions(labels, masks, sc_s, mp_s, device, evaluator=ev224)
            mp_s_np = mp_s.detach().cpu().numpy().astype(np.float32)
            top_vs_minor_rows.append({
                "dataset": dataset,
                "category": category,
                "side": side_choice,
                "arm": rot,
                "cols_392": int(enc_s["cols_per_scale"][0]),
                "cols_784": int(enc_s["cols_per_scale"][1]),
                "raw_kib": enc_s["raw_bytes"] / 1024.0,
                "rms_sin_mean": 0.5 * (decs_s[0]["angle"]["rms_sin"] + decs_s[1]["angle"]["rms_sin"]),
                "max_sin": max(decs_s[0]["angle"]["max_sin"], decs_s[1]["angle"]["max_sin"]),
                "aupro_05_pct": 100.0 * float(met_s["aupro_05"]),
                "pixel_ap_pct": 100.0 * float(met_s["pixel_ap"]),
                "image_auroc_pct": 100.0 * float(met_s["image_auroc"]),
                "paired_mae_vs_fp32": float(np.mean(np.abs(mp_s_np - fp32_ref_np))),
                "fp32_duality_max_diff": fp32_duality_max_diff,
            })

    # ------------------------------------------------------------------
    # M2-ext: Dev-27 FP32 Truncation Decomposition (s_0 vs s_T vs s_M)
    # ------------------------------------------------------------------
    trunc_rows: list[dict[str, Any]] = []
    # s_0 full already computed in fp32_pair_maps["minor"]
    met_s0 = evaluate_predictions(labels, masks, mtop1p_score(fp32_pair_maps["minor"]), fp32_pair_maps["minor"], device, evaluator=ev224)
    trunc_rows.append({
        "dataset": dataset,
        "category": category,
        "budget": "full",
        "tag": "fp32_s0_full",
        "side": "minor",
        "cols_392": int(spectra[0].k_minor),
        "cols_784": int(spectra[1].k_minor),
        "aupro_05_pct": 100.0 * float(met_s0["aupro_05"]),
        "pixel_ap_pct": 100.0 * float(met_s0["pixel_ap"]),
        "image_auroc_pct": 100.0 * float(met_s0["image_auroc"]),
        "delta_aupro_vs_s0": 0.0,
        "delta_ap_vs_s0": 0.0,
    })
    for b_lbl, b_bytes in (("64k", 64 * 1024), ("128k", 128 * 1024), ("256k", 256 * 1024)):
        # Use INT8 column caps (matching B+ vs top-INT8 H2 budgets)
        for side_choice, tag_pref in (("top", "fp32_sT_top"), ("minor", "fp32_sM_minor")):
            enc_ref = encode_class_bank(spectra, SubspaceCodecConfig(side_mode=side_choice, codec="int8", budget_bytes=b_bytes))
            caps_t = enc_ref["cols_per_scale"]
            heads_t = []
            for s in range(2):
                sd, ix, _ = selected_column_indices(spectra[s], side_choice, max_cols=caps_t[s])
                u_t = spectra[s].evecs[:, ix].contiguous().to(device=device, dtype=torch.float32)
                heads_t.append({"mu": spectra[s].mu.to(device=device), "Q": u_t, "side": sd, "dim": spectra[s].dim, "m": len(ix)})
            sc_t, mp_t = score_heads_multiscale(t_toks, heads_t, device)
            met_t = evaluate_predictions(labels, masks, sc_t, mp_t, device, evaluator=ev224)
            trunc_rows.append({
                "dataset": dataset,
                "category": category,
                "budget": b_lbl,
                "tag": f"{tag_pref}_{b_lbl}",
                "side": side_choice,
                "cols_392": int(caps_t[0]),
                "cols_784": int(caps_t[1]),
                "aupro_05_pct": 100.0 * float(met_t["aupro_05"]),
                "pixel_ap_pct": 100.0 * float(met_t["pixel_ap"]),
                "image_auroc_pct": 100.0 * float(met_t["image_auroc"]),
                "delta_aupro_vs_s0": 100.0 * (float(met_t["aupro_05"]) - float(met_s0["aupro_05"])),
                "delta_ap_vs_s0": 100.0 * (float(met_t["pixel_ap"]) - float(met_s0["pixel_ap"])),
            })

    # ------------------------------------------------------------------
    # M3: Cross-Scale Budget Allocation & Contiguous vs Strided (64k, 128k)
    # ------------------------------------------------------------------
    m3_rows: list[dict[str, Any]] = []
    for b_lbl, b_bytes in (("64k", 64 * 1024), ("128k", 128 * 1024)):
        # (a) Allocation sweep on locked v3 (2D-DCT-INT4, contiguous)
        enc_eq = encode_class_bank(
            spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", minor_strategy="contiguous", budget_bytes=b_bytes, allocation_mode="equal")
        )
        enc_rp = encode_class_bank(
            spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", minor_strategy="contiguous", budget_bytes=b_bytes, allocation_mode="rank_proportional")
        )
        caps_4060, bytes_4060 = allocate_weighted_caps(spectra, b_bytes, (0.4, 0.6), codec="int4_dct", minor_strategy="contiguous", alloc_label="fusion_40_60")
        spec_opt = allocate_spectral_optimal_caps(spectra, b_bytes, codec="int4_dct", minor_strategy="contiguous", fusion_weights=FUSION_WEIGHTS)

        alloc_specs = [
            ("v3_dct4", "equal_50_50", "contiguous", enc_eq["cols_per_scale"], int(enc_eq["raw_bytes"]), None),
            ("v3_dct4", "fusion_40_60", "contiguous", caps_4060, int(bytes_4060), None),
            ("v3_dct4", "rank_proportional", "contiguous", enc_rp["cols_per_scale"], int(enc_rp["raw_bytes"]), None),
            ("v3_dct4", "spectral_optimal", "contiguous", spec_opt["caps"], int(spec_opt["raw_bytes"]), spec_opt["objective_omitted_energy"]),
            ("v3_dct4", "equal_50_50", "strided", enc_eq["cols_per_scale"], int(enc_eq["raw_bytes"]), None),
        ]
        # (b) Contiguous vs Strided at 50/50 on B+ (INT8)
        enc_i8_eq = encode_class_bank(
            spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int8", minor_strategy="contiguous", budget_bytes=b_bytes, allocation_mode="equal")
        )
        alloc_specs.extend([
            ("bplus_int8", "equal_50_50", "contiguous", enc_i8_eq["cols_per_scale"], int(enc_i8_eq["raw_bytes"]), None),
            ("bplus_int8", "equal_50_50", "strided", enc_i8_eq["cols_per_scale"], int(enc_i8_eq["raw_bytes"]), None),
        ])

        for family, alloc_name, m_strat, caps_a, raw_b, obj_val in alloc_specs:
            rot_mode = "int4_dct_2d" if family == "v3_dct4" else "int8"
            heads_a, decs_a = [], []
            for s in range(2):
                sd, ix, _ = selected_column_indices(spectra[s], "adaptive", max_cols=caps_a[s], minor_strategy=m_strat)
                dec = encode_decode_rotation_basis(spectra[s].evecs[:, ix].contiguous(), spectra[s].mu, rot_mode, device, use_qr=True)
                decs_a.append(dec)
                heads_a.append({"mu": dec["mu"], "Q": dec["Q"], "side": sd, "dim": spectra[s].dim, "m": int(caps_a[s])})
            sc_a, mp_a = score_heads_multiscale(t_toks, heads_a, device)
            met_a = evaluate_predictions(labels, masks, sc_a, mp_a, device, evaluator=ev224)
            m3_rows.append({
                "dataset": dataset,
                "category": category,
                "budget": b_lbl,
                "family": family,
                "allocation": alloc_name,
                "minor_strategy": m_strat,
                "cols_392": int(caps_a[0]),
                "cols_784": int(caps_a[1]),
                "full_392": int(spectra[0].k_minor),
                "full_784": int(spectra[1].k_minor),
                "saturated_392": int(caps_a[0] >= spectra[0].k_minor),
                "saturated_784": int(caps_a[1] >= spectra[1].k_minor),
                "raw_bytes": int(raw_b),
                "raw_kib": raw_b / 1024.0,
                "spectral_obj_omitted": obj_val,
                "rms_sin_mean": 0.5 * (decs_a[0]["angle"]["rms_sin"] + decs_a[1]["angle"]["rms_sin"]),
                "max_sin": max(decs_a[0]["angle"]["max_sin"], decs_a[1]["angle"]["max_sin"]),
                "aupro_05_pct": 100.0 * float(met_a["aupro_05"]),
                "pixel_ap_pct": 100.0 * float(met_a["pixel_ap"]),
                "image_auroc_pct": 100.0 * float(met_a["image_auroc"]),
            })
            # Save key M3 maps for exploratory paired bootstrap
            if family == "v3_dct4" and (alloc_name in ("equal_50_50", "fusion_40_60", "spectral_optimal") or m_strat == "strided"):
                saved_maps[f"m3_{b_lbl}__{alloc_name}__{m_strat}"] = mp_a.detach().cpu().numpy().astype(np.float16)

    # Atomic save of maps + eigenspectra/angle spectra + JSON checkpoint
    maps_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(maps_npz_path, **saved_maps)
    np.savez_compressed(spec_npz_path, **angle_spectra_archive)

    result = {
        "dataset": dataset,
        "category": category,
        "mask_geometry": expected_mask_geometry(dataset),
        "extract_sec": ext_sec,
        "total_sec": time.perf_counter() - t0,
        "inverse_identity_audit": inverse_identity_audit,
        "m1_rows": m1_rows,
        "m2_leak_rows": m2_leak_rows,
        "top_vs_minor_rows": top_vs_minor_rows,
        "trunc_rows": trunc_rows,
        "m3_rows": m3_rows,
    }
    ckpt.save(unit_id, key_spec, result)
    max_id_res = max((r["build_identity_residual"] for r in m2_leak_rows), default=0.0)
    print(
        f"    [SAVED & VERIFIED] {dataset}/{category} in {result['total_sec']:.1f}s "
        f"(max build leakage residual={max_id_res:.2e})",
        flush=True,
    )

    del bf, tf, ev224, saved_maps, angle_spectra_archive, m_build_scales, m_test_norm_scales
    gc.collect()
    shutil.rmtree(tmp_mm, ignore_errors=True)
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Aggregation, Parity Check, Bootstrap, Main Figure & Report Generation
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _summarize_bootstrap_pair(
    pair_name: str,
    key_a: str,
    key_b: str,
    maps_dir: Path,
    *,
    n_resamples: int = 10_000,
    status: str = "prespecified",
) -> dict[str, Any]:
    ds_boots = {}
    for ds in ("mvtec_ad", "visa"):
        items = []
        for cat in DATASET_SOURCES[ds]["categories"]:
            npz_p = maps_dir / f"{ds}__{cat}_maps.npz"
            with np.load(npz_p, allow_pickle=False) as z:
                validate_npz_mask_geometry(z, ds, npz_p)
                item = {
                    "category": cat,
                    "masks": z["masks"].astype(bool),
                    "maps_a": z[key_a].astype(np.float32),
                    "maps_b": z[key_b].astype(np.float32),
                    "valid_loc": z["valid_loc"].astype(bool),
                }
                items.append(item)
        ds_boots[ds] = paired_image_bootstrap(items, n_resamples=n_resamples, fpr_cap=0.05, seed=0)

    dev_samples = 0.5 * (ds_boots["mvtec_ad"]["macro_samples_pp"] + ds_boots["visa"]["macro_samples_pp"])
    dev_low = float(np.percentile(dev_samples, 2.5))
    dev_high = float(np.percentile(dev_samples, 97.5))
    dev_mean = float(np.mean(dev_samples))

    if dev_low > 0.50:
        verdict = "WIN (> +0.50 pp)"
    elif dev_high < -0.50:
        verdict = "LOSS (< -0.50 pp)"
    elif dev_low >= -0.50 and dev_high <= 0.50:
        verdict = "EQUIVALENT (within +-0.50 pp)"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "pair": pair_name,
        "status": status,
        "key_a": key_a,
        "key_b": key_b,
        "dev_delta_pp": dev_mean,
        "dev_ci95_low_pp": dev_low,
        "dev_ci95_high_pp": dev_high,
        "verdict_050pp": verdict,
        "mvtec_delta_pp": float(ds_boots["mvtec_ad"]["macro_delta_mean_pp"]),
        "mvtec_ci95": [float(ds_boots["mvtec_ad"]["macro_ci95_low_pp"]), float(ds_boots["mvtec_ad"]["macro_ci95_high_pp"])],
        "visa_delta_pp": float(ds_boots["visa"]["macro_delta_mean_pp"]),
        "visa_ci95": [float(ds_boots["visa"]["macro_ci95_low_pp"]), float(ds_boots["visa"]["macro_ci95_high_pp"])],
    }


def run_locked_stage1_parity_check(drive_out: Path, m1_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare Stage 6 `int4_dct_2d` and `int4_raw` (full) against locked `stage1_h4_codecs.csv`."""
    h4_csv = drive_out / "stage1_h4_codecs.csv"
    if not h4_csv.is_file():
        return {"checked": False, "reason": "stage1_h4_codecs.csv not found"}

    locked: dict[tuple[str, str, str], dict[str, Any]] = {}
    with h4_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = row.get("tag", "")
            if tag in ("adaptive_int4_dct_full", "adaptive_int4_raw_full"):
                locked[(row["dataset"], row["category"], tag)] = {
                    "raw_bytes": int(float(row["raw_bytes"])),
                    "aupro_05_pct": float(row["aupro_05_pct"]),
                }

    checks = []
    max_aupro_diff = 0.0
    byte_mismatches = 0
    for r in m1_rows:
        if r["budget"] != "full" or r["arm"] not in ("int4_dct_2d", "int4_raw"):
            continue
        tag = "adaptive_int4_dct_full" if r["arm"] == "int4_dct_2d" else "adaptive_int4_raw_full"
        ref = locked.get((r["dataset"], r["category"], tag))
        if ref is None:
            continue
        b_ok = int(r["raw_bytes"]) == ref["raw_bytes"]
        if not b_ok:
            byte_mismatches += 1
        d_aupro = abs(float(r["aupro_05_pct"]) - ref["aupro_05_pct"])
        max_aupro_diff = max(max_aupro_diff, d_aupro)
        checks.append({
            "dataset": r["dataset"],
            "category": r["category"],
            "tag": tag,
            "byte_match": b_ok,
            "aupro_diff_pp": d_aupro,
        })

    passed = (len(checks) > 0) and (byte_mismatches == 0) and (max_aupro_diff <= 0.05)
    return {
        "checked": True,
        "n_pairs": len(checks),
        "byte_mismatches": byte_mismatches,
        "max_aupro_diff_pp": max_aupro_diff,
        "passed": passed,
    }


def _generate_main_figure(
    m1_rows: list[dict[str, Any]],
    m2_leak_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """Export paired category-level Raw vs 2D-DCT @ 64 KiB mechanism figure (PNG + PDF)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Gather paired category records at 64k
    m1_idx = {(r["dataset"], r["category"], r["arm"]): r for r in m1_rows if r["budget"] == "64k"}
    # Average leakage across 392 and 784 per category & arm at 64k
    lk_bucket: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in m2_leak_rows:
        if r["budget"] == "64k":
            lk_bucket.setdefault((r["dataset"], r["category"], r["arm"]), []).append(r)

    cats = [(ds, cat) for ds in ("mvtec_ad", "visa") for cat in DATASET_SOURCES[ds]["categories"]]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=220)
    colors = {"mvtec_ad": "#1f77b4", "visa": "#d62728"}
    labels_ds = {"mvtec_ad": "MVTec AD (15)", "visa": "VisA (12)"}

    # Panel (a): Paired RMS sin(theta) Raw vs 2D-DCT @ 64 KiB
    ax = axes[0]
    seen_leg = set()
    for ds, cat in cats:
        r_raw = m1_idx.get((ds, cat, "int4_raw"))
        r_dct = m1_idx.get((ds, cat, "int4_dct_2d"))
        if not (r_raw and r_dct):
            continue
        lbl = labels_ds[ds] if ds not in seen_leg else None
        seen_leg.add(ds)
        ax.plot([0, 1], [r_raw["rms_sin_mean"], r_dct["rms_sin_mean"]], "-o", color=colors[ds], alpha=0.65, lw=1.3, ms=4.5, label=lbl)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Raw INT4", "2D-DCT INT4"])
    ax.set_ylabel("Mean RMS $\\sin\\theta$ (vs FP32 matched)")
    ax.set_title("(a) Subspace Distortion @ 64 KiB")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    # Panel (b): Signed 3-term Spectral Leakage components (mean across 27 Dev classes @ 64 KiB)
    ax = axes[1]
    arms_b = ["int4_raw", "int4_dct_left", "int4_dct_right", "int4_dct_2d"]
    arm_labels = ["Raw", "1D-L", "1D-R", "2D-DCT"]
    top_vals, omit_vals, loss_vals, test_vals = [], [], [], []
    for arm in arms_b:
        t_v, o_v, l_v, tn_v = [], [], [], []
        for ds, cat in cats:
            recs = lk_bucket.get((ds, cat, arm), [])
            if recs:
                t_v.append(np.mean([x["build_top_leakage"] for x in recs]))
                o_v.append(np.mean([x["build_omitted_minor_leakage"] for x in recs]))
                l_v.append(np.mean([x["build_retained_minor_loss"] for x in recs]))
                tn_v.append(np.mean([x["test_normal_mean_delta"] for x in recs]))
        top_vals.append(float(np.mean(t_v)) if t_v else 0.0)
        omit_vals.append(float(np.mean(o_v)) if o_v else 0.0)
        loss_vals.append(float(np.mean(l_v)) if l_v else 0.0)
        test_vals.append(float(np.mean(tn_v)) if tn_v else 0.0)
    x = np.arange(len(arms_b))
    w = 0.25
    ax.bar(x - w, top_vals, width=w, color="#d62728", alpha=0.85, label="Top→Minor Leak (+)")
    ax.bar(x, omit_vals, width=w, color="#ff7f0e", alpha=0.85, label="Omitted Minor (+)")
    ax.bar(x + w, loss_vals, width=w, color="#1f77b4", alpha=0.85, label="Retained Loss (−)")
    ax.plot(x, test_vals, "kD--", ms=5.5, lw=1.4, label="Held-out Normal Δ (emp.)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    ax.set_ylabel("Signed Energy Shift (residual units)")
    ax.set_title("(b) 3-Term Signed Spectral Leakage @ 64 KiB")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="best")

    # Panel (c): Paired Held-out Normal p99 shift vs Defect-Interior Median shift (Raw vs 2D-DCT @ 64 KiB)
    ax = axes[2]
    for ds, cat in cats:
        r_raw = m1_idx.get((ds, cat, "int4_raw"))
        r_dct = m1_idx.get((ds, cat, "int4_dct_2d"))
        if not (r_raw and r_dct):
            continue
        ax.annotate(
            "",
            xy=(r_dct["normal_p99_shift"], r_dct["defect_interior_med_shift"]),
            xytext=(r_raw["normal_p99_shift"], r_raw["defect_interior_med_shift"]),
            arrowprops=dict(arrowstyle="->", color=colors[ds], alpha=0.5, lw=1.1),
        )
        ax.scatter(r_raw["normal_p99_shift"], r_raw["defect_interior_med_shift"], color=colors[ds], marker="x", s=28, alpha=0.8)
        ax.scatter(r_dct["normal_p99_shift"], r_dct["defect_interior_med_shift"], color=colors[ds], marker="o", s=28, alpha=0.9)
    ax.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax.axvline(0.0, color="gray", lw=0.8, ls=":")
    ax.scatter([], [], color="black", marker="x", label="Raw INT4")
    ax.scatter([], [], color="black", marker="o", label="2D-DCT INT4")
    ax.set_xlabel("Held-out Normal p99 Shift (vs FP32)")
    ax.set_ylabel("Defect-Interior Median Shift (vs FP32)")
    ax.set_title("(c) Score Shift Trajectory @ 64 KiB")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_dir / "stage6_fig_v3_mechanism.png", bbox_inches="tight")
    fig.savefig(out_dir / "stage6_fig_v3_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)


def _equal_dev_macro(rows: list[dict[str, Any]], key: str) -> tuple[float, float, float]:
    mv = [float(r[key]) for r in rows if r["dataset"] == "mvtec_ad"]
    vi = [float(r[key]) for r in rows if r["dataset"] == "visa"]
    m_mv = float(np.mean(mv)) if mv else float("nan")
    m_vi = float(np.mean(vi)) if vi else float("nan")
    return m_mv, m_vi, 0.5 * (m_mv + m_vi)


def aggregate_and_report(
    all_results: list[dict[str, Any]],
    drive_out: Path,
    out_dir: Path,
    *,
    n_bootstrap: int = 10_000,
) -> None:
    m1_rows = [r for res in all_results for r in res["m1_rows"]]
    m2_leak_rows = [r for res in all_results for r in res["m2_leak_rows"]]
    top_minor_rows = [r for res in all_results for r in res["top_vs_minor_rows"]]
    trunc_rows = [r for res in all_results for r in res["trunc_rows"]]
    m3_rows = [r for res in all_results for r in res["m3_rows"]]

    _write_csv(out_dir / "stage6_m1_rotation_per_cat.csv", m1_rows)
    _write_csv(out_dir / "stage6_m2_leakage_per_cat.csv", m2_leak_rows)
    _write_csv(out_dir / "stage6_m1_top_vs_minor_int4_full.csv", top_minor_rows)
    _write_csv(out_dir / "stage6_m2_truncation_fp32_per_cat.csv", trunc_rows)
    _write_csv(out_dir / "stage6_m3_allocation_per_cat.csv", m3_rows)

    # Parity acceptance check against locked Stage 1
    parity = run_locked_stage1_parity_check(drive_out, m1_rows)
    (out_dir / "stage6_parity_check.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    # Main Table summary CSV (Rotation ablation at full, 128k, 64k)
    main_table_rows: list[dict[str, Any]] = []
    for b_lbl in ("full", "128k", "64k"):
        arms_order = ["fp32_matched", "int8", "int4_raw", "int4_dct_left", "int4_dct_right", "int4_dct_2d", "int4_haar_left"]
        for arm in arms_order:
            sub = [r for r in m1_rows if r["budget"] == b_lbl and r["arm"] == arm]
            if not sub:
                continue
            mv_au, vi_au, dev_au = _equal_dev_macro(sub, "aupro_05_pct")
            mv_ap, vi_ap, dev_ap = _equal_dev_macro(sub, "pixel_ap_pct")
            _, _, dev_i = _equal_dev_macro(sub, "image_auroc_pct")
            _, _, dev_kb = _equal_dev_macro(sub, "raw_kib")
            _, _, dev_rms = _equal_dev_macro(sub, "rms_sin_mean")
            _, _, dev_max = _equal_dev_macro(sub, "max_sin")
            _, _, dev_p2l2 = _equal_dev_macro(sub, "peak_to_l2_max")
            main_table_rows.append({
                "budget": b_lbl,
                "arm": arm,
                "raw_kib_dev": round(dev_kb, 2),
                "peak_to_l2_max_dev": round(dev_p2l2, 4),
                "rms_sin_dev": round(dev_rms, 4),
                "max_sin_dev": round(dev_max, 4),
                "mvtec_aupro05_pct": round(mv_au, 3),
                "visa_aupro05_pct": round(vi_au, 3),
                "dev_aupro05_pct": round(dev_au, 3),
                "mvtec_pixel_ap_pct": round(mv_ap, 3),
                "visa_pixel_ap_pct": round(vi_ap, 3),
                "dev_pixel_ap_pct": round(dev_ap, 3),
                "dev_image_auroc_pct": round(dev_i, 3),
            })
    _write_csv(out_dir / "stage6_main_table_rotation.csv", main_table_rows)

    # Supplement Table summary CSV (Allocation & minor selection at 64k and 128k)
    supp_rows: list[dict[str, Any]] = []
    for b_lbl in ("64k", "128k"):
        seen_combos = []
        for r in m3_rows:
            if r["budget"] == b_lbl:
                c = (r["family"], r["allocation"], r["minor_strategy"])
                if c not in seen_combos:
                    seen_combos.append(c)
        for family, alloc, m_strat in seen_combos:
            sub = [r for r in m3_rows if r["budget"] == b_lbl and r["family"] == family and r["allocation"] == alloc and r["minor_strategy"] == m_strat]
            mv_au, vi_au, dev_au = _equal_dev_macro(sub, "aupro_05_pct")
            _, _, dev_ap = _equal_dev_macro(sub, "pixel_ap_pct")
            _, _, dev_kb = _equal_dev_macro(sub, "raw_kib")
            c392 = float(np.mean([r["cols_392"] for r in sub]))
            c784 = float(np.mean([r["cols_784"] for r in sub]))
            supp_rows.append({
                "budget": b_lbl,
                "family": family,
                "allocation": alloc,
                "minor_strategy": m_strat,
                "mean_cols_392": round(c392, 1),
                "mean_cols_784": round(c784, 1),
                "raw_kib_dev": round(dev_kb, 2),
                "mvtec_aupro05_pct": round(mv_au, 3),
                "visa_aupro05_pct": round(vi_au, 3),
                "dev_aupro05_pct": round(dev_au, 3),
                "dev_pixel_ap_pct": round(dev_ap, 3),
            })
    _write_csv(out_dir / "stage6_supp_table_allocation.csv", supp_rows)

    # Paired 10,000-resample image-cluster bootstrap
    maps_dir = out_dir / "maps_cache"
    boot_pairs = [
        ("PRIMARY_64k_dct2d_vs_dct_left", "m1_64k__int4_dct_2d", "m1_64k__int4_dct_left", "primary_prespecified"),
        ("PRIMARY_full_dct2d_vs_dct_left", "m1_full__int4_dct_2d", "m1_full__int4_dct_left", "primary_prespecified"),
        ("FACTORIAL_64k_dct_left_vs_raw", "m1_64k__int4_dct_left", "m1_64k__int4_raw", "descriptive_factorial"),
        ("FACTORIAL_64k_dct_right_vs_raw", "m1_64k__int4_dct_right", "m1_64k__int4_raw", "descriptive_factorial"),
        ("FACTORIAL_64k_dct2d_vs_raw", "m1_64k__int4_dct_2d", "m1_64k__int4_raw", "descriptive_factorial"),
        ("CONTROL_64k_dct2d_vs_haar_left", "m1_64k__int4_dct_2d", "m1_64k__int4_haar_left", "rotation_control"),
        ("CONTROL_64k_dct_left_vs_haar_left", "m1_64k__int4_dct_left", "m1_64k__int4_haar_left", "rotation_control"),
        ("FACTORIAL_full_dct2d_vs_raw", "m1_full__int4_dct_2d", "m1_full__int4_raw", "descriptive_factorial"),
        ("CONTROL_full_dct2d_vs_haar_left", "m1_full__int4_dct_2d", "m1_full__int4_haar_left", "rotation_control"),
        ("EXPLORATORY_64k_spectral_opt_vs_50_50", "m3_64k__spectral_optimal__contiguous", "m3_64k__equal_50_50__contiguous", "exploratory_dev"),
        ("EXPLORATORY_64k_strided_vs_contiguous", "m3_64k__equal_50_50__strided", "m3_64k__equal_50_50__contiguous", "exploratory_dev"),
        ("EXPLORATORY_128k_spectral_opt_vs_50_50", "m3_128k__spectral_optimal__contiguous", "m3_128k__equal_50_50__contiguous", "exploratory_dev"),
        ("EXPLORATORY_128k_strided_vs_contiguous", "m3_128k__equal_50_50__strided", "m3_128k__equal_50_50__contiguous", "exploratory_dev"),
    ]
    verdicts: list[dict[str, Any]] = []
    if n_bootstrap > 0:
        print(f"\n=== Running {n_bootstrap:,} Paired Image-Cluster Bootstrap Verdicts (Stage 6) ===", flush=True)
        for pname, ka, kb, st in boot_pairs:
            v = _summarize_bootstrap_pair(pname, ka, kb, maps_dir, n_resamples=n_bootstrap, status=st)
            verdicts.append(v)
    (out_dir / "stage6_bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

    # Export Main Figure (PNG + PDF)
    _generate_main_figure(m1_rows, m2_leak_rows, out_dir)

    # Write Markdown Report
    max_build_res = max((r["build_identity_residual"] for r in m2_leak_rows), default=0.0)
    lines = [
        "# STAGE 6 — SC203 v3 Subspace Geometry, Spectral Leakage & Allocation Report (Post-Blind Dev-27)",
        "",
        "> **Protocol Note:** Strictly additive post-Blind Dev analysis (`15 MVTec AD + 12 VisA`). "
        "Zero edits to locked core files or `stage4_lock_manifest.json`. Existing Blind numbers remain exclusively attributed to locked `B+` / `v3`.",
        "",
        f"- **Stage 1 Locked Parity Check:** `{parity}`",
        f"- **Max Build Spectral-Leakage Identity Residual (across 27 classes × 2 scales):** `{max_build_res:.3e}`",
        "",
        "## 1. Main Table — 2×2 DCT Rotation Ablation & Basis Geometry (Dev-27 Equal-Dataset Macro)",
        "| Budget | Arm | Raw KiB | Peak/L2 Max | RMS $\\sin\\theta$ | Max $\\sin\\theta$ | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | Dev Pixel AP |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in main_table_rows:
        lines.append(
            f"| `{r['budget']}` | `{r['arm']}` | {r['raw_kib_dev']:.1f} | {r['peak_to_l2_max_dev']:.4f} | "
            f"{r['rms_sin_dev']:.4f} | {r['max_sin_dev']:.4f} | {r['mvtec_aupro05_pct']:.2f}% | "
            f"{r['visa_aupro05_pct']:.2f}% | **{r['dev_aupro05_pct']:.2f}%** | {r['dev_pixel_ap_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin ±0.50 pp)",
        "| Contrast | Status | Dev Δ (pp) | 95% CI (pp) | MVTec Δ | VisA Δ | Verdict |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for v in verdicts:
        lines.append(
            f"| `{v['pair']}` | `{v['status']}` | {v['dev_delta_pp']:+.3f} | "
            f"[{v['dev_ci95_low_pp']:+.3f}, {v['dev_ci95_high_pp']:+.3f}] | "
            f"{v['mvtec_delta_pp']:+.3f} | {v['visa_delta_pp']:+.3f} | **{v['verdict_050pp']}** |"
        )

    lines.extend([
        "",
        "## 3. Supplement Table — Cross-Scale Budget Allocation & Minor Selection (64 & 128 KiB)",
        "| Budget | Family | Allocation | Minor Strategy | Mean Cols (392/784) | Raw KiB | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | Dev Pixel AP |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in supp_rows:
        lines.append(
            f"| `{r['budget']}` | `{r['family']}` | `{r['allocation']}` | `{r['minor_strategy']}` | "
            f"{r['mean_cols_392']:.1f} / {r['mean_cols_784']:.1f} | {r['raw_kib_dev']:.1f} | "
            f"{r['mvtec_aupro05_pct']:.2f}% | {r['visa_aupro05_pct']:.2f}% | **{r['dev_aupro05_pct']:.2f}%** | {r['dev_pixel_ap_pct']:.2f}% |"
        )

    report_text = "\n".join(lines) + "\n"
    (out_dir / "STAGE6_V3_GEOMETRY_REPORT.md").write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 6: SC203 v3 Subspace Geometry, Spectral Leakage & Allocation Study (Dev-27)")
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--datasets", nargs="+", default=["mvtec_ad", "visa"], choices=["mvtec_ad", "visa"])
    args = ap.parse_args()

    out_dir = args.drive_out / "stage6_v3_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(args.drive_out / "checkpoints")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[STAGE 6] device={device}, out_dir={out_dir}", flush=True)
    from sc203_bplus.features import load_dinov2_encoder

    encoder = load_dinov2_encoder("b14", device, max_block=8)
    haar_768 = haar_orthogonal_matrix(768, seed=HAAR_SEED, device=device, dtype=torch.float32)

    all_results: list[dict[str, Any]] = []
    for ds in args.datasets:
        for idx_c, cat in enumerate(DATASET_SOURCES[ds]["categories"]):
            res = process_category_stage6(
                ds,
                cat,
                args.datasets_dir,
                args.manifests_dir,
                out_dir,
                encoder,
                device,
                ckpt,
                haar_768=haar_768,
                run_inverse_check=(idx_c == 0),
            )
            all_results.append(res)

    if set(args.datasets) == {"mvtec_ad", "visa"}:
        aggregate_and_report(all_results, args.drive_out, out_dir, n_bootstrap=args.bootstrap)
    else:
        print("[STAGE 6] Subset run complete; skipping full Dev-27 report aggregation.", flush=True)


if __name__ == "__main__":
    main()
