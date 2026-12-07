"""Direction 1 (SC203 B+/v3 locked-core optimization) and Direction 2 (v4 ceiling-breaking) modules.

All codecs strictly preserve normal-only fitting: test images and ground-truth masks never
touch PCA spectra, GPTQ Hessians, spatial calibration grids, or global/layout heads.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
import struct
from time import perf_counter
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from sc203_bplus.subspace_codec import (
    MAGIC,
    PCASpectrum,
    SubspaceCodecConfig,
    allocate_columns_for_budget,
    bytes_per_column,
    dct2_matrix,
    dequantize_int8_columns,
    gaussian_blur_separable,
    mtop1p_score,
    principal_angle_sin_max,
    quantize_int8_columns,
    quantize_pack_int4_columns,
    select_basis,
    serialize_class_bank,
    deserialize_class_bank,
    unpack_dequant_int4_columns,
)


# ---------------------------------------------------------------------------
# Offline safetensors loader (identical architecture to sc203_bplus.features)
# ---------------------------------------------------------------------------

def load_offline_dinov2_b14(safetensors_path: str | bytes, device: torch.device) -> torch.nn.Module:
    import timm
    from safetensors.torch import load_file

    model = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False, dynamic_img_size=True)
    model.blocks = model.blocks[:10]
    sd = load_file(str(safetensors_path))
    model.load_state_dict(sd, assign=True)
    return model.eval().requires_grad_(False).half().to(device)


# ---------------------------------------------------------------------------
# Helpers for INT4 quantization, Hessian construction, GPTQ, H-ACIQ, Post-QR CD
# ---------------------------------------------------------------------------

CLIP_ALPHAS = (1.0, 0.95, 0.90, 0.80, 0.70)


def _pack_signed_int4(q_signed: torch.Tensor, scales_fp16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Pack integer tensor in [-7, 7] of shape (D, m) with FP16 scales (m,) into SC3B layout."""
    dim, cols = int(q_signed.shape[0]), int(q_signed.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return np.zeros((packed_rows, 0), dtype=np.uint8), np.zeros((0,), dtype=np.float16)
    q_u8 = (q_signed.clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8).cpu().numpy()
    if dim % 2 == 1:
        pad = np.full((1, cols), 8, dtype=np.uint8)
        q_u8 = np.concatenate([q_u8, pad], axis=0)
    low = q_u8[0::2, :] & 0x0F
    high = (q_u8[1::2, :] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_fp16.cpu().numpy())


def _unpack_int4_to_int8_tensor(packed: np.ndarray, dim: int, device: torch.device) -> torch.Tensor:
    cols = int(packed.shape[1])
    if cols == 0:
        return torch.zeros((dim, 0), device=device, dtype=torch.float32)
    p = torch.as_tensor(packed, device=device, dtype=torch.uint8)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.empty((p.shape[0] * 2, cols), device=device, dtype=torch.float32)
    out[0::2, :] = low.float()
    out[1::2, :] = high.float()
    return out[:dim, :]


def build_left_dct_hessian(spectrum: PCASpectrum, *, gamma: float = 0.01, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct H = C_D Sigma_build C_D^T + gamma * (tr(Sigma)/D) * I_D in float64.

    Returns (H_f64, C_D_f64).
    """
    dev = device if device is not None else torch.device("cpu")
    dim = spectrum.dim
    c_d = dct2_matrix(dim, device=dev, dtype=torch.float64)
    evecs = spectrum.evecs.to(device=dev, dtype=torch.float64)
    evals = spectrum.evals.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    # C_D @ U @ diag(lambda) @ U^T @ C_D^T
    cu = c_d @ evecs
    h_mat = (cu * evals[None, :]) @ cu.T
    h_mat = 0.5 * (h_mat + h_mat.T)
    damp = gamma * float(evals.sum().item()) / float(dim)
    h_mat.diagonal().add_(max(damp, 1e-12))
    return h_mat, c_d


def build_top_leakage_matrix(spectrum: PCASpectrum, *, device: torch.device | None = None) -> torch.Tensor:
    """Compute Sigma_top = U_top diag(lambda_top) U_top^T (D, D) in float32."""
    dev = device if device is not None else torch.device("cpu")
    u_top = spectrum.evecs[:, : spectrum.k_top].to(device=dev, dtype=torch.float32)
    lam_top = spectrum.evals[: spectrum.k_top].to(device=dev, dtype=torch.float32)
    sig_top = (u_top * lam_top[None, :]) @ u_top.T
    return 0.5 * (sig_top + sig_top.T)


def quantize_int4_mse_clip(v: torch.Tensor, alphas: tuple[float, ...] = CLIP_ALPHAS) -> tuple[np.ndarray, np.ndarray]:
    """S1: per-column MSE-optimal INT4 clipping after FP16 scale rounding."""
    x = v.float()
    dim, cols = int(x.shape[0]), int(x.shape[1])
    if cols == 0:
        return _pack_signed_int4(torch.zeros((dim, 0)), torch.zeros((0,), dtype=torch.float16))

    amax = x.abs().amax(dim=0)  # (cols,)
    best_err = torch.full((cols,), float("inf"), device=x.device, dtype=torch.float32)
    best_q = torch.zeros((dim, cols), device=x.device, dtype=torch.int16)
    best_s = torch.zeros((cols,), device=x.device, dtype=torch.float16)

    for alpha in alphas:
        s_fp16 = ((alpha * amax) / 7.0).clamp_min(1e-7).to(torch.float16)
        s_eff = s_fp16.float().clamp_min(1e-7)
        q = (x / s_eff[None, :]).round().clamp(-7, 7).to(torch.int16)
        x_hat = q.float() * s_eff[None, :]
        err = (x - x_hat).square().sum(dim=0)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better[None, :], q, best_q)
        best_s = torch.where(better, s_fp16, best_s)

    return _pack_signed_int4(best_q, best_s)


def _select_h_clip_scales(v: torch.Tensor, h_mat: torch.Tensor, alphas: tuple[float, ...] = CLIP_ALPHAS) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose per-column FP16 scale minimizing e^T H e = tr(E^T H E) per column."""
    x = v.to(dtype=torch.float64, device=h_mat.device)
    dim, cols = int(x.shape[0]), int(x.shape[1])
    if cols == 0:
        return torch.zeros((cols,), dtype=torch.float16, device=x.device), torch.zeros((dim, 0), dtype=torch.int16, device=x.device)

    amax = x.abs().amax(dim=0)
    best_loss = torch.full((cols,), float("inf"), device=x.device, dtype=torch.float64)
    best_q = torch.zeros((dim, cols), device=x.device, dtype=torch.int16)
    best_s = torch.zeros((cols,), device=x.device, dtype=torch.float16)

    for alpha in alphas:
        s_fp16 = ((alpha * amax) / 7.0).clamp_min(1e-7).to(torch.float16)
        s_eff = s_fp16.to(torch.float64).clamp_min(1e-7)
        q = (x / s_eff[None, :]).round().clamp(-7, 7).to(torch.int16)
        e = x - q.to(torch.float64) * s_eff[None, :]
        # per-column quadratic form diag(E^T H E)
        he = h_mat @ e
        loss = (e * he).sum(dim=0)
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_q = torch.where(better[None, :], q, best_q)
        best_s = torch.where(better, s_fp16, best_s)

    return best_s, best_q


def quantize_int4_h_clip(v: torch.Tensor, h_mat: torch.Tensor, alphas: tuple[float, ...] = CLIP_ALPHAS) -> tuple[np.ndarray, np.ndarray]:
    """S1_H: per-column H-norm optimal INT4 clipping."""
    best_s, best_q = _select_h_clip_scales(v, h_mat, alphas=alphas)
    return _pack_signed_int4(best_q, best_s)


def quantize_int4_gptq(
    v: torch.Tensor,
    h_mat: torch.Tensor,
    *,
    use_h_clip: bool = False,
    alphas: tuple[float, ...] = CLIP_ALPHAS,
) -> tuple[np.ndarray, np.ndarray]:
    """S2 / S2_Hclip: Spectral-leakage-aware GPTQ across the D=768 rows of left-DCT basis V.

    Because H is identical for all m columns, the inverse Cholesky factor L of H^{-1} is computed
    ONCE (O(D^3)), and all m columns are quantized in parallel row-by-row (O(D^2 m)).
    """
    dev = h_mat.device
    w = v.to(device=dev, dtype=torch.float64).clone()
    dim, cols = int(w.shape[0]), int(w.shape[1])
    if cols == 0:
        return _pack_signed_int4(torch.zeros((dim, 0)), torch.zeros((0,), dtype=torch.float16))

    if use_h_clip:
        scales_fp16, _ = _select_h_clip_scales(w, h_mat, alphas=alphas)
    else:
        scales_f32 = (w.abs().amax(dim=0).float() / 7.0).clamp_min(1e-7)
        scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.to(torch.float64).clamp_min(1e-7)  # (cols,)

    # Compute H^{-1} and upper-triangular Cholesky factor matching standard GPTQ (Frantar et al., ICLR 2023)
    # Using Cholesky of H directly: H^{-1} = inv_L^T inv_L or Cholesky of H^{-1}
    h_inv = torch.linalg.inv(h_mat)
    h_inv = 0.5 * (h_inv + h_inv.T)
    # Upper Cholesky U_chol of H^{-1}: U_chol^T @ U_chol = H^{-1}, or cholesky(..., upper=True)
    h_inv_chol = torch.linalg.cholesky(h_inv, upper=True)

    q_mat = torch.zeros((dim, cols), device=dev, dtype=torch.int16)
    # Sequential over i=0..D-1, vectorized across all m columns simultaneously!
    for i in range(dim):
        d_ii = h_inv_chol[i, i].clamp_min(1e-12)
        w_row = w[i, :]
        q_row = (w_row / scales_eff).round().clamp(-7, 7)
        q_mat[i, :] = q_row.to(torch.int16)
        w_hat_row = q_row * scales_eff
        err_scaled = (w_row - w_hat_row) / d_ii
        if i + 1 < dim:
            # Update remaining rows j > i: W[i+1:, :] -= outer(h_inv_chol[i, i+1:], err_scaled)
            w[i + 1 :, :].addr_(h_inv_chol[i, i + 1 :], err_scaled, alpha=-1.0)

    return _pack_signed_int4(q_mat, scales_fp16)


def refine_post_qr_cd(
    packed: np.ndarray,
    scales_fp16: np.ndarray,
    c_d: torch.Tensor,
    sig_top: torch.Tensor,
    *,
    top_k_coords: int = 32,
    n_sweeps: int = 1,
) -> np.ndarray:
    """S2_QRCD: Fast post-QR coordinate descent on top sensitive coordinates per column.

    Directly reduces post-QR spectral leakage tr(Q^T Sigma_top Q) without adding bytes.
    """
    dev = c_d.device
    dim, cols = int(c_d.shape[0]), int(packed.shape[1])
    if cols == 0:
        return packed

    c_d_f = c_d.to(dtype=torch.float32, device=dev)
    sig_f = sig_top.to(dtype=torch.float32, device=dev)
    # Precompute C_D @ Sigma_top (D, D) so gradient in DCT domain is 2 * C_D @ Sigma_top @ U_hat ...
    # Actually d/dU_hat tr(Q^T Sigma_top Q) = 2 (I - Q Q^T) Sigma_top Q R^{-T}.
    c_sig = c_d_f @ sig_f  # (D, D)

    q_int = _unpack_int4_to_int8_tensor(packed, dim, dev).round().to(torch.int16)
    s_eff = torch.as_tensor(scales_fp16, device=dev, dtype=torch.float32).clamp_min(1e-7)

    for _ in range(n_sweeps):
        v_hat = q_int.float() * s_eff[None, :]
        u_hat = c_d_f.T @ v_hat
        q_mat, r_mat = torch.linalg.qr(u_hat, mode="reduced")
        # Baseline leakage
        sq = sig_f @ q_mat
        cur_leak = float((q_mat * sq).sum().item())

        # Compute exact gradient wrt V_hat = C_D^T V_hat -> dL/dV_hat = 2 * C_D @ (I - Q Q^T) @ Sigma_top @ Q @ R^{-T}
        # Solve R^T X^T = (...)^T -> grad_U = 2 * (sq - q_mat @ (q_mat.T @ sq)) @ R^{-T}
        proj_sq = sq - q_mat @ (q_mat.T @ sq)
        try:
            grad_u = torch.linalg.solve_triangular(r_mat.T, proj_sq.T, upper=False).T
        except RuntimeError:
            break
        grad_v = (2.0 * (c_d_f @ grad_u)) * s_eff[None, :]  # step sensitivity for +-1 nibble flip

        # Pick top-K candidate (row, col) moves that stay within [-7, 7]
        # Candidate sign is opposite gradient
        step_dir = -torch.sign(grad_v).to(torch.int16)
        can_move = (q_int + step_dir).abs() <= 7
        score_cand = torch.where(can_move, grad_v.abs(), torch.zeros_like(grad_v))
        flat_vals, flat_idx = torch.topk(score_cand.reshape(-1), k=min(top_k_coords, score_cand.numel()))

        # Test candidates sequentially (very fast: QR of 768 x 80..240 takes ~0.5 ms on GPU!)
        for fv, fi in zip(flat_vals.tolist(), flat_idx.tolist()):
            if fv <= 0.0:
                break
            r_idx = fi // cols
            c_idx = fi % cols
            delta_q = int(step_dir[r_idx, c_idx].item())
            if delta_q == 0:
                continue
            new_q_val = int(q_int[r_idx, c_idx].item()) + delta_q
            if abs(new_q_val) > 7:
                continue
            # Trial rank-1 update to u_hat[:, c_idx]
            delta_u_col = c_d_f[r_idx, :] * (float(delta_q) * float(s_eff[c_idx].item()))
            u_hat[:, c_idx] += delta_u_col
            q_try, _ = torch.linalg.qr(u_hat, mode="reduced")
            try_leak = float((q_try * (sig_f @ q_try)).sum().item())
            if try_leak < cur_leak - 1e-7:
                q_int[r_idx, c_idx] = new_q_val
                cur_leak = try_leak
            else:
                u_hat[:, c_idx] -= delta_u_col

    packed_out, _ = _pack_signed_int4(q_int, torch.as_tensor(scales_fp16, dtype=torch.float16))
    return packed_out


# ---------------------------------------------------------------------------
# Generalized Encoder / Loader / Scorer supporting both Dir 1 and Dir 2
# ---------------------------------------------------------------------------

def allocate_columns_weighted(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    scale_alloc_weights: tuple[float, ...],
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[list[int], bool]:
    """Allocate columns with custom scale weights (e.g. (0.4, 0.6) matching fusion weights)."""
    if config.budget_bytes is None:
        return allocate_columns_for_budget(spectra, config, extra_arrays=extra_arrays)

    # Use dummy overhead estimate via sc203_bplus helper by temporarily checking caps
    _, alloc_ok = allocate_columns_for_budget(spectra, config, extra_arrays=extra_arrays)
    if not alloc_ok:
        return [0] * len(spectra), False

    from sc203_bplus.subspace_codec import _estimate_fixed_overhead_bytes
    overhead = _estimate_fixed_overhead_bytes(spectra, config, extra_arrays=extra_arrays)
    remaining = config.budget_bytes - overhead
    if remaining < 0:
        return [0] * len(spectra), False

    full_ranks = [
        sp.k_top if (config.side_mode == "top" or (config.side_mode == "adaptive" and sp.adaptive_side == "top")) else sp.k_minor
        for sp in spectra
    ]
    w_sum = sum(scale_alloc_weights)
    weights = [w / w_sum for w in scale_alloc_weights]
    caps = []
    for sp, w, fr in zip(spectra, weights, full_ranks, strict=True):
        bpc = bytes_per_column(sp.dim, config.codec)
        alloc_b = int(math.floor(remaining * w))
        caps.append(min(fr, max(0, alloc_b // bpc)))
    return caps, True


def encode_dir1_arm(
    spectra: list[PCASpectrum],
    arm_name: str,
    *,
    budget_bytes: int | None = None,
    device: torch.device | None = None,
) -> dict:
    """Encode any Direction 1 arm into exact SC3B binary format.

    arm_name in {
      'B0', 'B1', 'C0', 'C1', 'S1', 'S1_H', 'S2', 'S2_Hclip', 'S2_QRCD', 'S2_W4060'
    }
    """
    dev = device if device is not None else torch.device("cpu")
    if arm_name == "B0":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int8", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "std"
        alloc_weights = None
    elif arm_name == "B1":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int8", use_qr=False, budget_bytes=budget_bytes)
        quant_mode = "std"
        alloc_weights = None
    elif arm_name == "C0":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "dct_2d"
        alloc_weights = None
    elif arm_name == "C1":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "dct_left"
        alloc_weights = None
    elif arm_name == "S1":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "s1_mse_clip"
        alloc_weights = None
    elif arm_name == "S1_H":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "s1_h_clip"
        alloc_weights = None
    elif arm_name == "S2":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "s2_gptq"
        alloc_weights = None
    elif arm_name == "S2_Hclip":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "s2_gptq_hclip"
        alloc_weights = None
    elif arm_name == "S2_QRCD":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "s2_gptq_qrcd"
        alloc_weights = None
    elif arm_name == "S2_W4060":
        cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
        quant_mode = "s2_gptq"
        alloc_weights = (0.4, 0.6)
    else:
        raise ValueError(f"Unknown Direction 1 arm: {arm_name}")

    if alloc_weights is not None:
        caps, alloc_ok = allocate_columns_weighted(spectra, cfg, alloc_weights)
    else:
        caps, alloc_ok = allocate_columns_for_budget(spectra, cfg)

    # Precompute Hessians per scale once (fast for D=768)
    scale_h: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(spectra)
    if quant_mode in ("s1_h_clip", "s2_gptq", "s2_gptq_hclip", "s2_gptq_qrcd"):
        for idx, sp in enumerate(spectra):
            scale_h[idx] = build_left_dct_hessian(sp, gamma=0.01, device=dev)

    def _encode_one(idx: int, sp: PCASpectrum, cap: int) -> tuple[dict, dict[str, np.ndarray], torch.Tensor]:
        chosen_side, u_true, full_m = select_basis(sp, cfg.side_mode, max_cols=cap, minor_strategy=cfg.minor_strategy)
        dim, m = int(u_true.shape[0]), int(u_true.shape[1])
        mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
        arrays: dict[str, np.ndarray] = {"mu": mu_fp16}

        if cfg.codec == "int8":
            q, sc = quantize_int8_columns(u_true)
            arrays["basis"] = q
            arrays["scales"] = sc
        elif quant_mode == "dct_2d":
            if m > 0:
                c_d = dct2_matrix(dim, dtype=torch.float32)
                c_m = dct2_matrix(m, dtype=torch.float32)
                v = (c_d @ u_true) @ c_m.T
            else:
                v = u_true
            packed, sc = quantize_pack_int4_columns(v)
            arrays["basis"] = packed
            arrays["scales"] = sc
        elif quant_mode == "dct_left":
            if m > 0:
                c_d = dct2_matrix(dim, dtype=torch.float32)
                v = c_d @ u_true
            else:
                v = u_true
            packed, sc = quantize_pack_int4_columns(v)
            arrays["basis"] = packed
            arrays["scales"] = sc
        elif quant_mode == "s1_mse_clip":
            if m > 0:
                c_d = dct2_matrix(dim, dtype=torch.float32, device=dev)
                v = c_d @ u_true.to(dev)
            else:
                v = u_true.to(dev)
            packed, sc = quantize_int4_mse_clip(v)
            arrays["basis"] = packed
            arrays["scales"] = sc
        elif quant_mode == "s1_h_clip":
            h_mat, c_d = scale_h[idx]  # type: ignore[misc]
            v = (c_d.float() @ u_true.to(dev)) if m > 0 else u_true.to(dev)
            packed, sc = quantize_int4_h_clip(v, h_mat)
            arrays["basis"] = packed
            arrays["scales"] = sc
        elif quant_mode in ("s2_gptq", "s2_gptq_hclip", "s2_gptq_qrcd"):
            h_mat, c_d = scale_h[idx]  # type: ignore[misc]
            v = (c_d.float() @ u_true.to(dev)) if m > 0 else u_true.to(dev)
            packed, sc = quantize_int4_gptq(v, h_mat, use_h_clip=(quant_mode == "s2_gptq_hclip"))
            if quant_mode == "s2_gptq_qrcd" and m > 0:
                sig_top = build_top_leakage_matrix(sp, device=dev)
                packed = refine_post_qr_cd(packed, sc, c_d, sig_top, top_k_coords=32, n_sweeps=1)
            arrays["basis"] = packed
            arrays["scales"] = sc
        else:
            raise ValueError(quant_mode)

        sm = {
            "dim": dim,
            "m": m,
            "full_m": full_m,
            "k_top": sp.k_top,
            "side": chosen_side,
            "codec": cfg.codec,
            "arrays": {
                name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                for name, arr in arrays.items()
            },
        }
        return sm, arrays, u_true

    def _pack(cur_caps: list[int]) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
        for idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            sm, arrs, u_true = _encode_one(idx, sp, cap)
            scale_metas.append(sm)
            true_bases.append(u_true)
            for name in sorted(arrs.keys()):
                ordered.append(arrs[name])
        header = {
            "v": 1,
            "side_mode": cfg.side_mode,
            "codec": cfg.codec,
            "use_qr": cfg.use_qr,
            "minor_strategy": cfg.minor_strategy,
            "alloc": "weighted_40_60" if alloc_weights else cfg.allocation_mode,
            "sw": list(cfg.scale_weights),
            "scales": scale_metas,
            "extra_arrays": {},
        }
        if arm_name not in ("B0", "B1", "C0"):
            header["meta"] = {"arm": arm_name}
        return serialize_class_bank(header, ordered), header, true_bases

    raw_bytes, header, true_bases = _pack(caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": len(zlib.compress(raw_bytes, level=6)),
        "basis_only_bytes": sum(int(sm["arrays"]["basis"]["nbytes"]) for sm in header["scales"]),
        "feasible": bool(feasible),
        "payload_sha256": sha256(raw_bytes).hexdigest(),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "cfg": cfg,
    }


def compute_build_spectral_leakage(spectrum: PCASpectrum, q_hat: torch.Tensor) -> tuple[float, float]:
    """Compute exact build-normal score inflation:

    Returns (total_leakage, top_leakage) where:
      total_leakage = tr(Q^T Sigma_build Q)
      top_leakage   = tr(Q^T Sigma_top Q)
    """
    if q_hat.shape[1] == 0:
        return 0.0, 0.0
    q = q_hat.to(dtype=torch.float64, device="cpu")
    u = spectrum.evecs.to(dtype=torch.float64, device="cpu")
    lam = spectrum.evals.to(dtype=torch.float64, device="cpu")
    proj = u.T @ q  # (D, m)
    per_mode = (proj.square().sum(dim=1)) * lam
    total_leak = float(per_mode.sum().item())
    top_leak = float(per_mode[: spectrum.k_top].sum().item())
    return total_leak, top_leak


# ---------------------------------------------------------------------------
# Direction 2: Next-Gen v4 Modules (Soft-Spectral, Spatial Grid, Global+Layout)
# ---------------------------------------------------------------------------

def fit_soft_spectral_weights(
    spectrum: PCASpectrum,
    m_cols: int,
    *,
    tau_base: float = 0.99,
) -> np.ndarray:
    """Compute smooth Tikhonov spectral weights g_j = sqrt(lam_0 / (lam_j + lam_0)) for tail columns.

    Uses the eigenvalues corresponding to the m_cols smallest minor directions [D-m_cols, D).
    lam_0 is set to the 99% variance eigenvalue threshold (or median minor eigenvalue),
    so extreme sensor noise directions near D-1 are bounded rather than over-amplified,
    while transition directions (e.g. 0.975..0.99) retain informative anomaly signal.
    """
    if m_cols <= 0:
        return np.zeros((0,), dtype=np.float16)
    evals = spectrum.evals.double().clamp_min(1e-8)
    total = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total
    k99 = int(torch.searchsorted(cum, torch.tensor(tau_base, dtype=torch.float64)).item()) + 1
    k99 = min(max(1, k99), spectrum.dim - 1)
    lam_0 = float(evals[k99].item())
    tail_evals = evals[spectrum.dim - m_cols : spectrum.dim]
    # Regularized inverse weighting with gentle exponent 0.5 (Tikhonov sqrt)
    # Clamped to [0.35, 1.40] for numerical stability and normalized to mean 1.0
    g = torch.sqrt(lam_0 / (tail_evals + lam_0)).clamp(0.35, 1.40)
    g = g / g.mean().clamp_min(1e-6)
    return np.ascontiguousarray(g.cpu().numpy().astype(np.float16))


def encode_v4_bank(
    spectra_b59: list[PCASpectrum],
    *,
    codec: str = "int4_dct",
    use_gptq: bool = True,
    use_soft_weights: bool = True,
    budget_bytes: int | None = None,
    extra_arrays: dict[str, np.ndarray] | None = None,
    device: torch.device | None = None,
) -> dict:
    """Encode a v4 bank on blocks 5..9 using minor spectrum (optionally down to EV=0.975) + soft weights."""
    dev = device if device is not None else torch.device("cpu")
    # If soft weights enabled and budget allows wider tail (tau=0.975), expand k_minor view
    eff_spectra: list[PCASpectrum] = []
    for sp in spectra_b59:
        if use_soft_weights:
            cum = torch.cumsum(sp.evals, dim=0) / sp.evals.sum().clamp_min(1e-12)
            k975 = int(torch.searchsorted(cum, torch.tensor(0.975, dtype=torch.float64)).item()) + 1
            k975 = min(max(1, k975), sp.dim - 1)
            eff_spectra.append(PCASpectrum(
                mu=sp.mu, evals=sp.evals, evecs=sp.evecs,
                k_top=k975, dim=sp.dim, n_tokens=sp.n_tokens, ev_threshold=0.975,
            ))
        else:
            eff_spectra.append(sp)

    cfg = SubspaceCodecConfig(side_mode="minor", codec=codec, use_qr=True, budget_bytes=budget_bytes)
    # Equal or fusion 40/60 split under budget
    caps, alloc_ok = allocate_columns_weighted(eff_spectra, cfg, (0.4, 0.6), extra_arrays=extra_arrays)

    # Reserve bytes for per-scale soft weight vectors if enabled (2 bytes per column)
    if use_soft_weights and budget_bytes is not None:
        total_w_bytes = sum(2 * c for c in caps) + 128
        reduced_budget = max(0, budget_bytes - total_w_bytes)
        cfg_tmp = SubspaceCodecConfig(side_mode="minor", codec=codec, use_qr=True, budget_bytes=reduced_budget)
        caps, alloc_ok = allocate_columns_weighted(eff_spectra, cfg_tmp, (0.4, 0.6), extra_arrays=extra_arrays)

    scale_h = [build_left_dct_hessian(sp, gamma=0.01, device=dev) for sp in eff_spectra] if (codec == "int4_dct" and use_gptq) else None

    def _pack_v4(cur_caps: list[int]) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
        all_extras = dict(extra_arrays) if extra_arrays else {}
        for idx, (sp, cap) in enumerate(zip(eff_spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(sp, "minor", max_cols=cap, minor_strategy="contiguous")
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            arrays: dict[str, np.ndarray] = {"mu": mu_fp16}
            if codec == "int8":
                q, sc = quantize_int8_columns(u_true)
                arrays["basis"] = q
                arrays["scales"] = sc
            elif codec == "int4_dct":
                if use_gptq and scale_h is not None:
                    h_mat, c_d = scale_h[idx]
                    v = (c_d.float() @ u_true.to(dev)) if m > 0 else u_true.to(dev)
                    packed, sc = quantize_int4_gptq(v, h_mat, use_h_clip=False)
                else:
                    c_d = dct2_matrix(dim, dtype=torch.float32)
                    v = (c_d @ u_true) if m > 0 else u_true
                    packed, sc = quantize_pack_int4_columns(v)
                arrays["basis"] = packed
                arrays["scales"] = sc
            else:
                raise ValueError(codec)

            if use_soft_weights:
                all_extras[f"soft_w_{idx}"] = fit_soft_spectral_weights(spectra_b59[idx], m, tau_base=0.99)

            scale_metas.append({
                "dim": dim, "m": m, "full_m": full_m, "k_top": sp.k_top,
                "side": chosen_side, "codec": codec,
                "arrays": {
                    name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                    for name, arr in arrays.items()
                },
            })
            true_bases.append(u_true)
            for name in sorted(arrays.keys()):
                ordered.append(arrays[name])

        extra_meta = {}
        for name in sorted(all_extras.keys()):
            arr = np.ascontiguousarray(all_extras[name])
            extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            ordered.append(arr)

        header = {
            "v": 2,
            "side_mode": "minor",
            "codec": codec,
            "use_qr": True,
            "minor_strategy": "contiguous",
            "alloc": "weighted_40_60",
            "sw": [0.4, 0.6],
            "scales": scale_metas,
            "extra_arrays": extra_meta,
            "meta": {"soft_weights": use_soft_weights},
        }
        return serialize_class_bank(header, ordered), header, true_bases

    raw_bytes, header, true_bases = _pack_v4(caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack_v4(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": len(zlib.compress(raw_bytes, level=6)),
        "basis_only_bytes": sum(int(sm["arrays"]["basis"]["nbytes"]) for sm in header["scales"]),
        "feasible": bool(feasible),
        "payload_sha256": sha256(raw_bytes).hexdigest(),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "cfg": cfg,
    }


def score_v4_raw_maps(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> list[torch.Tensor]:
    """Compute per-scale raw spatial residual maps (N, H_p, W_p), applying soft spectral weights if present."""
    heads = loaded_bank["heads"]
    extra = loaded_bank["extra_arrays"]
    raw_maps: list[torch.Tensor] = []
    for idx, (tok, head) in enumerate(zip(tokens_per_scale, heads, strict=True)):
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        mu = head["mu"]
        q_mat = head["Q"]
        m = head["m"]
        soft_key = f"soft_w_{idx}"
        soft_w = torch.as_tensor(extra[soft_key], device=device, dtype=torch.float32) if soft_key in extra else None

        out_chunks = []
        for start in range(0, n_imgs, batch_size):
            x = tok[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z = x - mu
            if m == 0:
                err = torch.zeros(z.shape[0], device=device, dtype=torch.float32)
            else:
                proj = z @ q_mat
                if soft_w is not None and len(soft_w) == m:
                    proj = proj * soft_w[None, :]
                err = proj.square().sum(dim=-1)
            out_chunks.append(err.reshape(-1, side_p, side_p))
        raw_maps.append(torch.cat(out_chunks, dim=0))
    return raw_maps


def fit_spatial_norm_grid(
    build_raw_maps: list[torch.Tensor],
    *,
    grid_size: int = 14,
) -> dict[str, np.ndarray]:
    """Fit 14x14 normal-calibrated median & scale (IQR) grids strictly from build-normal maps.

    Total extra bytes per scale: 14*14*2 (FP16 median + FP16 scale) * 2 bytes = 784 B (or UINT8 quantized = 392 B).
    Here we store quantized INT8/UINT8 or FP16 compactly:
      For 14x14 UINT8 median + UINT8 iqr + 4 FP16 scalars = 196*2 + 8 = 400 B per scale (800 B total)!
    """
    extras: dict[str, np.ndarray] = {}
    for idx, m_raw in enumerate(build_raw_maps):
        # m_raw: (N_build, H_p, W_p) on GPU/CPU
        pooled = F.adaptive_avg_pool2d(m_raw.unsqueeze(1).float(), (grid_size, grid_size)).squeeze(1)  # (N, 14, 14)
        med = torch.quantile(pooled, 0.50, dim=0)
        q75 = torch.quantile(pooled, 0.75, dim=0)
        q25 = torch.quantile(pooled, 0.25, dim=0)
        iqr = (q75 - q25).clamp_min(1e-4)
        # Robust positive scale floor so smooth areas don't explode
        global_med = float(med.median().item())
        global_iqr = float(iqr.median().item())
        scale_grid = torch.maximum(iqr, torch.full_like(iqr, max(global_iqr * 0.5, 1e-4)))

        # Store compactly as FP16 (14*14*2 = 392 bytes each -> 784 B/scale; total 1.5 KiB) or UINT8 (400 B/scale)
        # Let's use UINT8 with min/range FP16 so it's strictly <= 400 B/scale!
        def _u8_pack(t: torch.Tensor) -> tuple[np.ndarray, float, float]:
            t_min = float(t.min().item())
            t_span = max(float(t.max().item()) - t_min, 1e-6)
            q = ((t - t_min) / t_span * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            return q, t_min, t_span

        q_med, med_min, med_span = _u8_pack(med)
        q_sc, sc_min, sc_span = _u8_pack(scale_grid)
        extras[f"sp_med_q_{idx}"] = q_med
        extras[f"sp_sc_q_{idx}"] = q_sc
        extras[f"sp_meta_{idx}"] = np.array([med_min, med_span, sc_min, sc_span, global_med, global_iqr], dtype=np.float16)
    return extras


def apply_spatial_norm_and_contrast(
    raw_maps: list[torch.Tensor],
    extra_arrays: dict[str, np.ndarray],
    *,
    out_size: tuple[int, int] = (224, 224),
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    spatial_alpha: float = 0.5,
    contrast_beta: float = 0.15,
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply blended spatial z-normalization + local-contrast enhancement + multiscale fusion."""
    device = raw_maps[0].device
    fused = None
    for idx, (m_raw, w) in enumerate(zip(raw_maps, scale_weights, strict=True)):
        if f"sp_med_q_{idx}" in extra_arrays and spatial_alpha > 0.0:
            meta = extra_arrays[f"sp_meta_{idx}"].astype(np.float32)
            med_min, med_span, sc_min, sc_span, g_med, g_iqr = (float(v) for v in meta)
            q_med = torch.as_tensor(extra_arrays[f"sp_med_q_{idx}"], device=device, dtype=torch.float32)
            q_sc = torch.as_tensor(extra_arrays[f"sp_sc_q_{idx}"], device=device, dtype=torch.float32)
            med_grid = med_min + (q_med / 255.0) * med_span
            sc_grid = sc_min + (q_sc / 255.0) * sc_span

            # Upsample smooth grid to patch resolution
            h_p, w_p = m_raw.shape[-2:]
            med_up = F.interpolate(med_grid[None, None], size=(h_p, w_p), mode="bilinear", align_corners=False)[0, 0]
            sc_up = F.interpolate(sc_grid[None, None], size=(h_p, w_p), mode="bilinear", align_corners=False)[0, 0]

            # Raw global standardized score vs spatially standardized score, softly blended
            z_raw = (m_raw - g_med) / max(g_iqr, 1e-4)
            z_sp = (m_raw - med_up[None]) / sc_up[None].clamp_min(1e-4)
            m_norm = (1.0 - spatial_alpha) * z_raw + spatial_alpha * z_sp
        else:
            m_norm = m_raw

        up = F.interpolate(m_norm.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if contrast_beta > 0.0:
            # Local-contrast residual suppresses smooth global background drift while sharpening point defects
            local_bg = F.avg_pool2d(up.unsqueeze(1), kernel_size=15, stride=1, padding=7).squeeze(1)
            up = up - contrast_beta * local_bg
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)

    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused


def compute_layout_descriptor(tokens_392: torch.Tensor) -> torch.Tensor:
    """Compute compact 4x4 spatial layout descriptor from 28x28 patch tokens (N, 784, D) -> (N, 4*D/8=384).

    Groups 768 channels by 16 -> 48 dims per 4x4 cell -> 16*48 = 768-D, L2-normalized.
    Captures object count and spatial arrangement for logical anomalies!
    """
    n, n_p, d = tokens_392.shape
    s = int(round(math.sqrt(n_p)))
    x = tokens_392.float().reshape(n, s, s, d).permute(0, 3, 1, 2)  # (N, D, 28, 28)
    grid = F.adaptive_avg_pool2d(x, (4, 4))  # (N, D, 4, 4)
    # Channel-group pool 768 -> 48
    g = grid.reshape(n, 48, d // 48, 4, 4).mean(dim=2).reshape(n, -1)  # (N, 768)
    return F.normalize(g, dim=-1)


def apply_v4_blend_and_score(
    raw_maps: list[torch.Tensor],
    *,
    out_size: tuple[int, int] = (224, 224),
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    sharp_blend: bool = False,
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upsample, smooth (standard k=3 sigma=4 or sharp v2-style 0.75*raw + 0.25*blur(k=3,sigma=2)), and fuse."""
    fused = None
    for m_raw, w in zip(raw_maps, scale_weights, strict=True):
        up = F.interpolate(m_raw.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if sharp_blend:
            up = 0.75 * up + 0.25 * gaussian_blur_separable(up, k_size=3, sigma=2.0)
        elif blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)

    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused


def fit_compact_global_layout_head(
    build_gd: torch.Tensor,
    build_early: torch.Tensor,
    build_layout: torch.Tensor,
    cal_gd: torch.Tensor,
    cal_early: torch.Tensor,
    cal_layout: torch.Tensor,
    cal_map_scores: torch.Tensor,
    *,
    k_deep: int = 12,
    k_early: int = 8,
    k_layout: int = 12,
    weight_deep: float = 0.05,
    weight_early: float = 0.04,
    weight_layout: float = 0.03,
) -> dict[str, np.ndarray]:
    """Fit compact INT8 PCA residual global+layout head (~3.5 KiB total) on build, calibrate quantiles on calibration."""
    def _fit_one(x_build: torch.Tensor, x_cal: torch.Tensor, k_keep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        xb = x_build.float()
        mu = xb.mean(dim=0)
        xbc = xb - mu
        _, sv, vt = torch.linalg.svd(xbc, full_matrices=False)
        k = min(k_keep, max(1, len(sv) - 1), xb.shape[1] - 1)
        basis = vt[:k].T
        q_mat, sc = quantize_int8_columns(basis)
        proj_basis = torch.as_tensor(q_mat, dtype=torch.float32, device=xb.device) * torch.as_tensor(sc, dtype=torch.float32, device=xb.device)[None, :]
        xcc = x_cal.float().to(xb.device) - mu
        p = xcc @ proj_basis
        res = (xcc.square().sum(dim=1) - p.square().sum(dim=1)).clamp_min(0.0).sqrt()
        r50 = float(torch.quantile(res, 0.50).item())
        r90 = float(torch.quantile(res, 0.90).item())
        riqr = max(r90 - r50, 1e-4)
        return mu.cpu().numpy().astype(np.float16), q_mat, sc, r50, riqr

    m_d, q_d, s_d, r50_d, iqr_d = _fit_one(build_gd, cal_gd, k_deep)
    m_e, q_e, s_e, r50_e, iqr_e = _fit_one(build_early, cal_early, k_early)
    m_l, q_l, s_l, r50_l, iqr_l = _fit_one(build_layout, cal_layout, k_layout)

    m50 = float(torch.quantile(cal_map_scores.float(), 0.50).item())
    m90 = float(torch.quantile(cal_map_scores.float(), 0.90).item())
    miqr = max(m90 - m50, 1e-4)

    stats = np.array([
        m50, miqr,
        r50_d, iqr_d, weight_deep,
        r50_e, iqr_e, weight_early,
        r50_l, iqr_l, weight_layout,
    ], dtype=np.float32)

    return {
        "gh_mu_d": m_d, "gh_q_d": q_d, "gh_s_d": s_d,
        "gh_mu_e": m_e, "gh_q_e": q_e, "gh_s_e": s_e,
        "gh_mu_l": m_l, "gh_q_l": q_l, "gh_s_l": s_l,
        "gh_stats": stats,
    }


def score_compact_global_layout_head(
    map_scores: torch.Tensor,
    gd: torch.Tensor,
    early: torch.Tensor,
    layout: torch.Tensor,
    extra_arrays: dict[str, np.ndarray],
) -> torch.Tensor:
    dev = map_scores.device
    st = extra_arrays["gh_stats"].astype(np.float32)
    m50, miqr, r50_d, iqr_d, w_d, r50_e, iqr_e, w_e, r50_l, iqr_l, w_l = (float(v) for v in st)

    def _res(desc: torch.Tensor, prefix: str) -> torch.Tensor:
        mu = torch.as_tensor(extra_arrays[f"gh_mu_{prefix}"], device=dev, dtype=torch.float32)
        q = torch.as_tensor(extra_arrays[f"gh_q_{prefix}"], device=dev, dtype=torch.float32)
        sc = torch.as_tensor(extra_arrays[f"gh_s_{prefix}"], device=dev, dtype=torch.float32)
        proj_b = q * sc[None, :]
        xc = desc.to(device=dev, dtype=torch.float32) - mu[None, :]
        p = xc @ proj_b
        return (xc.square().sum(dim=1) - p.square().sum(dim=1)).clamp_min(0.0).sqrt()

    zm = (map_scores.float() - m50) / miqr
    zd = (_res(gd, "d") - r50_d) / iqr_d
    ze = (_res(early, "e") - r50_e) / iqr_e
    zl = (_res(layout, "l") - r50_l) / iqr_l
    return zm + w_d * F.softplus(zd - 1.0) + w_e * F.softplus(ze - 1.0) + w_l * F.softplus(zl - 1.0)
