"""SC203-compatible PCA Subspace Codec + Budget-Honest SC3C Calibrated Container.

Exact parity with `sc203_bplus/subspace_codec.py` (two-pass Float64 PCA, adaptive complement duality,
per-column INT8 & 2D-DCT Packed-INT4 + load-time reduced QR, cancellation-free residuals, k=3 sigma=4
separable Gaussian blur, 0.4/0.6 fusion, mtop1p image score) while adding strict budget reservation
and end-to-end serialization for Direction 1 (`CompactINT8Router` + `ScaleCalibratorParams`).
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct
from time import perf_counter
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from .calibrator import (
    CalibratorConfig,
    CompactINT8Router,
    ScaleCalibratorParams,
    apply_scale_calibrator,
    fit_scale_calibrator,
)

MAGIC_SC3C = b"SC3C"
VALID_SIDES = ("top", "minor", "adaptive")
VALID_CODECS = ("fp16", "int8", "int4_raw", "int4_dct")


@dataclass
class PCASpectrum:
    mu: torch.Tensor
    evals: torch.Tensor
    evecs: torch.Tensor
    k_top: int
    dim: int
    n_tokens: int
    ev_threshold: float

    @property
    def k_minor(self) -> int:
        return self.dim - self.k_top

    @property
    def adaptive_side(self) -> str:
        return "top" if self.k_top <= self.k_minor else "minor"

    @property
    def adaptive_rank(self) -> int:
        return min(self.k_top, self.k_minor)


@dataclass(frozen=True)
class CodecConfig:
    side_mode: str = "adaptive"
    codec: str = "int8"                    # fp16 | int8 | int4_raw | int4_dct
    use_qr: bool = True
    budget_bytes: int | None = 256 * 1024  # None = full-rank
    allocation_mode: str = "equal"
    scale_weights: tuple[float, ...] = (0.4, 0.6)
    blur_ksize: int = 3
    blur_sigma: float = 4.0

    def __post_init__(self) -> None:
        if self.side_mode not in VALID_SIDES:
            raise ValueError(f"Invalid side_mode: {self.side_mode}")
        if self.codec not in VALID_CODECS:
            raise ValueError(f"Invalid codec: {self.codec}")


def fit_pca_spectrum(
    tokens: np.ndarray | torch.Tensor,
    *,
    device: torch.device | None = None,
    ev_threshold: float = 0.99,
    chunk_size: int = 16384,
) -> PCASpectrum:
    """Exact two-pass Float64 streaming PCA matching `sc203_bplus/subspace_codec.py`."""
    if isinstance(tokens, torch.Tensor):
        flat = tokens.reshape(-1, tokens.shape[-1])
        total_tokens, dim = int(flat.shape[0]), int(flat.shape[1])
        work_dev = device if device is not None else flat.device
        mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
        for start in range(0, total_tokens, chunk_size):
            mu += flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64).sum(dim=0)
        mu /= total_tokens
        cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
        for start in range(0, total_tokens, chunk_size):
            c = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64) - mu
            cov += c.T @ c
    else:
        # Memory-safe streaming over numpy memmaps `(N, P, D)` or `(M, D)`
        arr = tokens
        if arr.ndim == 3:
            n_imgs, n_patches, dim = [int(s) for s in arr.shape]
            total_tokens = n_imgs * n_patches
            work_dev = device if device is not None else torch.device("cpu")
            img_bs = max(1, chunk_size // max(n_patches, 1))
            mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
            for start in range(0, n_imgs, img_bs):
                blk = torch.as_tensor(np.asarray(arr[start : start + img_bs]), device=work_dev, dtype=torch.float64)
                mu += blk.reshape(-1, dim).sum(dim=0)
            mu /= total_tokens
            cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
            for start in range(0, n_imgs, img_bs):
                blk = torch.as_tensor(np.asarray(arr[start : start + img_bs]), device=work_dev, dtype=torch.float64)
                c = blk.reshape(-1, dim) - mu
                cov += c.T @ c
        elif arr.ndim == 2:
            total_tokens, dim = int(arr.shape[0]), int(arr.shape[1])
            work_dev = device if device is not None else torch.device("cpu")
            mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
            for start in range(0, total_tokens, chunk_size):
                blk = torch.as_tensor(np.asarray(arr[start : start + chunk_size]), device=work_dev, dtype=torch.float64)
                mu += blk.sum(dim=0)
            mu /= total_tokens
            cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
            for start in range(0, total_tokens, chunk_size):
                blk = torch.as_tensor(np.asarray(arr[start : start + chunk_size]), device=work_dev, dtype=torch.float64)
                c = blk - mu
                cov += c.T @ c
        else:
            raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(arr.shape)}")

    if total_tokens < 2:
        raise ValueError("PCA requires at least 2 tokens")
    cov /= max(total_tokens - 1, 1)
    cov = 0.5 * (cov + cov.T)

    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]

    total_var = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total_var
    k_top = int(torch.searchsorted(cum, torch.tensor(ev_threshold, dtype=torch.float64, device=work_dev)).item()) + 1
    k_top = min(max(1, k_top), dim)

    return PCASpectrum(
        mu=mu.float().cpu().contiguous(),
        evals=evals.cpu().contiguous(),
        evecs=evecs.float().cpu().contiguous(),
        k_top=k_top,
        dim=dim,
        n_tokens=total_tokens,
        ev_threshold=float(ev_threshold),
    )


def dct2_matrix(n: int, *, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if n <= 0:
        return torch.empty((0, 0), device=device, dtype=dtype)
    k = torch.arange(n, device=device, dtype=torch.float64)[:, None]
    j = torch.arange(n, device=device, dtype=torch.float64)[None, :]
    mat = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * n))
    mat[0] *= math.sqrt(1.0 / n)
    if n > 1:
        mat[1:] *= math.sqrt(2.0 / n)
    return mat.to(dtype=dtype)


def quantize_int8_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    x = matrix.float()
    if x.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=0) / 127.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q = (x / scales_eff[None, :]).round().clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(scales_fp16.cpu().numpy())


def dequantize_int8_columns(q: np.ndarray, scales: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.as_tensor(q, device=device, dtype=torch.float32)
        * torch.as_tensor(scales, device=device, dtype=torch.float32)[None, :]
    )


def quantize_pack_int4_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    x = matrix.float()
    dim, cols = int(x.shape[0]), int(x.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return np.zeros((packed_rows, 0), dtype=np.uint8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=0) / 7.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q_signed = (x / scales_eff[None, :]).round().clamp(-7, 7).to(torch.int16)
    q_u8 = (q_signed + 8).to(torch.uint8).cpu().numpy()
    if dim % 2 == 1:
        q_u8 = np.concatenate([q_u8, np.full((1, cols), 8, dtype=np.uint8)], axis=0)
    packed = ((q_u8[0::2, :] & 0x0F) | ((q_u8[1::2, :] & 0x0F) << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_fp16.cpu().numpy())


def unpack_dequant_int4_columns(packed: np.ndarray, scales: np.ndarray, dim: int, device: torch.device) -> torch.Tensor:
    cols = int(packed.shape[1])
    if cols == 0:
        return torch.zeros((dim, 0), device=device, dtype=torch.float32)
    p = torch.as_tensor(packed, device=device, dtype=torch.uint8)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.empty((p.shape[0] * 2, cols), device=device, dtype=torch.float32)
    out[0::2, :] = low.float()
    out[1::2, :] = high.float()
    return out[:dim, :] * torch.as_tensor(scales, device=device, dtype=torch.float32)[None, :]


def bytes_per_column(dim: int, codec: str) -> int:
    if codec == "fp16":
        return 2 * dim
    if codec == "int8":
        return dim + 2
    if codec in ("int4_raw", "int4_dct"):
        return ((dim + 1) // 2) + 2
    raise ValueError(f"Unknown codec: {codec}")


def _encode_scale_pca(
    spectrum: PCASpectrum,
    side_mode: str,
    codec: str,
    max_cols: int | None,
) -> tuple[dict, dict[str, np.ndarray]]:
    chosen = spectrum.adaptive_side if side_mode == "adaptive" else side_mode
    dim = spectrum.dim
    full_m = spectrum.k_top if chosen == "top" else spectrum.k_minor
    m = full_m if max_cols is None else min(full_m, max(0, int(max_cols)))
    if m == 0:
        u_true = torch.zeros((dim, 0), dtype=torch.float32)
    elif chosen == "top":
        u_true = spectrum.evecs[:, :m].contiguous()
    else:
        u_true = spectrum.evecs[:, dim - m : dim].contiguous()

    arrays: dict[str, np.ndarray] = {
        "mu": np.ascontiguousarray(spectrum.mu.numpy().astype(np.float16))
    }
    if codec == "fp16":
        arrays["basis"] = np.ascontiguousarray(u_true.numpy().astype(np.float16))
    elif codec == "int8":
        q, sc = quantize_int8_columns(u_true)
        arrays["basis"] = q
        arrays["scales"] = sc
    elif codec == "int4_raw":
        packed, sc = quantize_pack_int4_columns(u_true)
        arrays["basis"] = packed
        arrays["scales"] = sc
    elif codec == "int4_dct":
        if m > 0:
            c_d = dct2_matrix(dim, dtype=torch.float32)
            c_m = dct2_matrix(m, dtype=torch.float32)
            v = (c_d @ u_true) @ c_m.T
        else:
            v = u_true
        packed, sc = quantize_pack_int4_columns(v)
        arrays["basis"] = packed
        arrays["scales"] = sc
    else:
        raise ValueError(f"Unknown codec: {codec}")

    meta = {
        "dim": dim,
        "m": m,
        "full_m": full_m,
        "k_top": spectrum.k_top,
        "side": chosen,
        "codec": codec,
        "arrays": {
            name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            for name, arr in arrays.items()
        },
    }
    return meta, arrays


def _serialize_sc3c(header: dict, ordered_arrays: list[np.ndarray]) -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    chunks = [MAGIC_SC3C, struct.pack("<I", len(header_bytes)), header_bytes]
    for arr in ordered_arrays:
        chunks.append(np.ascontiguousarray(arr).tobytes())
    return b"".join(chunks)


def deserialize_sc3c_bank(payload: bytes) -> tuple[dict, list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    if len(payload) < 8 or payload[:4] != MAGIC_SC3C:
        raise ValueError("Invalid SC3C magic header")
    hlen = struct.unpack("<I", payload[4:8])[0]
    offset = 8 + hlen
    if offset > len(payload):
        raise ValueError("Truncated SC3C header")
    header = json.loads(payload[8:offset].decode("utf-8"))

    pca_arrays: list[dict[str, np.ndarray]] = []
    for sm in header["scales"]:
        arr_dict: dict[str, np.ndarray] = {}
        for name in sorted(sm["arrays"].keys()):
            spec = sm["arrays"][name]
            nbytes = int(spec["nbytes"])
            raw = payload[offset : offset + nbytes]
            if len(raw) != nbytes:
                raise ValueError(f"Truncated PCA array {name}")
            arr_dict[name] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
            offset += nbytes
        pca_arrays.append(arr_dict)

    cal_arrays: list[dict[str, np.ndarray]] = []
    for cm in header.get("calibrators", []):
        arr_dict = {}
        for name in sorted(cm["arrays"].keys()):
            spec = cm["arrays"][name]
            nbytes = int(spec["nbytes"])
            raw = payload[offset : offset + nbytes]
            if len(raw) != nbytes:
                raise ValueError(f"Truncated calibrator array {name}")
            arr_dict[name] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
            offset += nbytes
        cal_arrays.append(arr_dict)

    if offset != len(payload):
        raise ValueError(f"Trailing bytes in SC3C payload: {len(payload) - offset}")
    return header, pca_arrays, cal_arrays


def _calibrator_arrays_and_meta(
    router: CompactINT8Router,
    params: ScaleCalibratorParams | None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Build fixed-size calibrator array dict (exact byte length invariant before & after fitting stats)."""
    k = router.num_routes
    if params is None:
        slope_a = np.ones(k, dtype=np.float32)
        intercept_b = np.zeros(k, dtype=np.float32)
        sup_bits = np.zeros(int(math.ceil(k / 8.0)), dtype=np.uint8)
        cal_mode = "placeholder"
        bypass_identity = False
    else:
        slope_a = np.ascontiguousarray(params.slope_a.astype(np.float32))
        intercept_b = np.ascontiguousarray(params.intercept_b.astype(np.float32))
        sup_bits = params.pack_supported_bits()
        cal_mode = params.config.cal_mode
        bypass_identity = bool(params.config.cal_mode == "A0_raw" or params.config.blend_eta == 0.0)

    arrs = {
        "centers_q": np.ascontiguousarray(router.centers_q),
        "centers_sc": np.ascontiguousarray(router.centers_sc),
        "slope_a": slope_a,
        "intercept_b": intercept_b,
        "supported_bits": sup_bits,
    }
    meta = {
        "router_type": router.router_type,
        "input_dim": int(router.input_dim),
        "router_dim": int(router.router_dim),
        "coord_seed": int(router.coord_seed),
        "num_routes": int(k),
        "cal_mode": cal_mode,
        "bypass_identity": bypass_identity,
        "arrays": {
            name: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
            for name, a in arrs.items()
        },
    }
    return meta, arrs


def _pack_sc3c(
    spectra: list[PCASpectrum],
    codec_cfg: CodecConfig,
    caps: list[int],
    routers: list[CompactINT8Router] | None,
    cal_params: list[ScaleCalibratorParams | None] | None,
) -> tuple[bytes, dict]:
    scale_metas = []
    ordered: list[np.ndarray] = []
    for sp, cap in zip(spectra, caps, strict=True):
        sm, arrs = _encode_scale_pca(sp, codec_cfg.side_mode, codec_cfg.codec, max_cols=cap)
        scale_metas.append(sm)
        for name in sorted(arrs.keys()):
            ordered.append(arrs[name])

    cal_metas = []
    if routers is not None:
        param_list = cal_params if cal_params is not None else [None] * len(routers)
        for rtr, prm in zip(routers, param_list, strict=True):
            cm, arrs = _calibrator_arrays_and_meta(rtr, prm)
            cal_metas.append(cm)
            for name in sorted(arrs.keys()):
                ordered.append(arrs[name])

    header = {
        "v": 1,
        "side_mode": codec_cfg.side_mode,
        "codec": codec_cfg.codec,
        "use_qr": codec_cfg.use_qr,
        "alloc": codec_cfg.allocation_mode,
        "sw": list(codec_cfg.scale_weights),
        "cal_enabled": routers is not None,
        "scales": scale_metas,
        "calibrators": cal_metas,
    }
    return _serialize_sc3c(header, ordered), header


def allocate_pca_caps_with_reserved_calibrator(
    spectra: list[PCASpectrum],
    codec_cfg: CodecConfig,
    routers: list[CompactINT8Router] | None,
) -> tuple[list[int], bool]:
    """Allocate per-scale PCA columns strictly under `budget_bytes` after reserving exact calibrator bytes."""
    full_ranks = [
        sp.k_top if (codec_cfg.side_mode == "top" or (codec_cfg.side_mode == "adaptive" and sp.adaptive_side == "top")) else sp.k_minor
        for sp in spectra
    ]
    if codec_cfg.budget_bytes is None:
        return full_ranks, True

    zero_payload, _ = _pack_sc3c(spectra, codec_cfg, [0] * len(spectra), routers, None)
    # Margin for slightly longer JSON numbers & cal_mode string when finalized
    overhead = len(zero_payload) + 64
    remaining = int(codec_cfg.budget_bytes) - overhead
    if remaining < 0:
        return [0] * len(spectra), False

    n_scales = len(spectra)
    weights = [1.0 / n_scales] * n_scales
    caps = []
    for sp, w, fr in zip(spectra, weights, full_ranks, strict=True):
        bpc = bytes_per_column(sp.dim, codec_cfg.codec)
        caps.append(min(fr, max(0, int(math.floor(remaining * w)) // bpc)))
    return caps, True


def build_pure_bplus_bank(
    spectra: list[PCASpectrum],
    codec_cfg: CodecConfig,
) -> dict:
    """Encode pure SC203 B+/v3 bank (no calibrator payload) strictly enforcing `budget_bytes`."""
    caps, alloc_ok = allocate_pca_caps_with_reserved_calibrator(spectra, codec_cfg, routers=None)
    raw_bytes, header = _pack_sc3c(spectra, codec_cfg, caps, None, None)
    cur_caps = list(caps)
    if codec_cfg.budget_bytes is not None:
        while len(raw_bytes) > codec_cfg.budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header = _pack_sc3c(spectra, codec_cfg, cur_caps, None, None)
        if len(raw_bytes) > codec_cfg.budget_bytes:
            raise ValueError(f"Bank infeasible: {len(raw_bytes)} > {codec_cfg.budget_bytes}")

    return {
        "payload": raw_bytes,
        "header": header,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": len(zlib.compress(raw_bytes, level=6)),
        "pca_cols": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides": [str(sm["side"]) for sm in header["scales"]],
        "cal_payload_bytes": 0,
        "payload_sha256": sha256(raw_bytes).hexdigest(),
        "feasible": bool(alloc_ok and (codec_cfg.budget_bytes is None or len(raw_bytes) <= codec_cfg.budget_bytes)),
    }


def build_calibrated_bank(
    spectra: list[PCASpectrum],
    routers: list[CompactINT8Router],
    cal_tokens_per_scale: list[np.ndarray | torch.Tensor],
    codec_cfg: CodecConfig,
    cal_cfg: CalibratorConfig,
    device: torch.device,
    *,
    cal_routes_per_scale: list[torch.Tensor] | None = None,
    batch_size: int = 32,
) -> dict:
    """Strict Codex construction order:
    1. Reserve exact calibrator payload bytes & allocate remaining budget to PCA columns.
    2. Finalize deployed PCA bank (quantized + QR).
    3. Score `calibration/good` tokens with THAT exact deployed PCA bank.
    4. Fit Shrinkage-Reanchored calibration stats on those deployed calibration scores.
    5. Serialize final SC3C container and assert `len(raw_bytes) <= budget_bytes`.
    """
    caps, alloc_ok = allocate_pca_caps_with_reserved_calibrator(spectra, codec_cfg, routers=routers)
    cur_caps = list(caps)

    # First ensure placeholder container strictly obeys budget_bytes (reserving 32B slack for cal_mode string)
    def _fits(c_list: list[int]) -> tuple[bytes, dict]:
        return _pack_sc3c(spectra, codec_cfg, c_list, routers, None)

    probe_bytes, _ = _fits(cur_caps)
    if codec_cfg.budget_bytes is not None:
        # Reserve 32 extra bytes for longer cal_mode string vs "placeholder"
        limit = int(codec_cfg.budget_bytes) - 32
        while len(probe_bytes) > limit and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            probe_bytes, _ = _fits(cur_caps)

    # Step 2: Build & load exact reduced PCA bank (no calibration applied yet) for calibration scoring
    pca_only_bytes, _ = _pack_sc3c(spectra, codec_cfg, cur_caps, None, None)
    loaded_pca = load_sc3c_bank(pca_only_bytes, device)

    # Step 3 & 4: Score calibration images on exact deployed PCA bank, then fit calibration stats
    cal_params_list: list[ScaleCalibratorParams] = []
    for s_idx, (tok_cal, head, rtr) in enumerate(zip(cal_tokens_per_scale, loaded_pca["heads"], routers, strict=True)):
        raw_cal_maps = score_single_scale_tokens(tok_cal, head, device, batch_size=batch_size)
        if cal_routes_per_scale is not None:
            routes_cal = cal_routes_per_scale[s_idx]
        else:
            routes_cal = rtr.route_tokens_3d(tok_cal, device, image_batch=batch_size)
        params = fit_scale_calibrator(
            raw_cal_maps,
            routes_cal,
            num_routes=rtr.num_routes,
            config=cal_cfg,
        )
        cal_params_list.append(params)

    # Step 5: Serialize final SC3C container & strictly enforce budget_bytes!
    final_bytes, header = _pack_sc3c(spectra, codec_cfg, cur_caps, routers, cal_params_list)
    if codec_cfg.budget_bytes is not None and len(final_bytes) > codec_cfg.budget_bytes:
        # Rare edge case if cal_mode string was unusually long: decrement 1 PCA col and refit cleanly
        while len(final_bytes) > codec_cfg.budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            pca_only_bytes, _ = _pack_sc3c(spectra, codec_cfg, cur_caps, None, None)
            loaded_pca = load_sc3c_bank(pca_only_bytes, device)
            cal_params_list = []
            for s_idx, (tok_cal, head, rtr) in enumerate(zip(cal_tokens_per_scale, loaded_pca["heads"], routers, strict=True)):
                raw_cal_maps = score_single_scale_tokens(tok_cal, head, device, batch_size=batch_size)
                routes_cal = cal_routes_per_scale[s_idx] if cal_routes_per_scale is not None else rtr.route_tokens_3d(tok_cal, device, image_batch=batch_size)
                cal_params_list.append(fit_scale_calibrator(raw_cal_maps, routes_cal, num_routes=rtr.num_routes, config=cal_cfg))
            final_bytes, header = _pack_sc3c(spectra, codec_cfg, cur_caps, routers, cal_params_list)
        if len(final_bytes) > codec_cfg.budget_bytes:
            raise ValueError(f"Calibrated bank infeasible: {len(final_bytes)} > {codec_cfg.budget_bytes}")

    cal_payload_bytes = sum(
        sum(int(spec["nbytes"]) for spec in cm["arrays"].values()) for cm in header["calibrators"]
    )
    return {
        "payload": final_bytes,
        "pca_only_payload": pca_only_bytes,
        "header": header,
        "cal_params": cal_params_list,
        "raw_bytes": len(final_bytes),
        "pca_only_raw_bytes": len(pca_only_bytes),
        "zip_bytes": len(zlib.compress(final_bytes, level=6)),
        "pca_cols": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides": [str(sm["side"]) for sm in header["scales"]],
        "cal_payload_bytes": int(cal_payload_bytes),
        "payload_sha256": sha256(final_bytes).hexdigest(),
        "feasible": bool(alloc_ok and (codec_cfg.budget_bytes is None or len(final_bytes) <= codec_cfg.budget_bytes)),
    }


def load_sc3c_bank(payload: bytes, device: torch.device) -> dict:
    """Deserialize SC3C bank, reconstruct PCA Q (with reduced QR) and optional calibrator tables on `device`."""
    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    _sync()
    t0 = perf_counter()
    header, pca_arrays, cal_arrays = deserialize_sc3c_bank(payload)
    use_qr = bool(header.get("use_qr", True))
    t_des = (perf_counter() - t0) * 1000.0

    heads = []
    q_vram_bytes = 0
    t_dq = 0.0
    t_qr = 0.0
    for sm, arrs in zip(header["scales"], pca_arrays, strict=True):
        dim = int(sm["dim"])
        m = int(sm["m"])
        codec = str(sm["codec"])
        side = str(sm["side"])

        _sync()
        ta = perf_counter()
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)
        if m == 0:
            q_mat = torch.zeros((dim, 0), device=device, dtype=torch.float32)
            _sync()
            t_dq += (perf_counter() - ta) * 1000.0
        else:
            if codec == "fp16":
                u_hat = torch.as_tensor(arrs["basis"], device=device, dtype=torch.float32)
            elif codec == "int8":
                u_hat = dequantize_int8_columns(arrs["basis"], arrs["scales"], device)
            elif codec == "int4_raw":
                u_hat = unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, device)
            elif codec == "int4_dct":
                v_hat = unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, device)
                c_d = dct2_matrix(dim, device=device, dtype=torch.float32)
                u_hat = c_d.T @ v_hat
            else:
                raise ValueError(f"Unknown codec: {codec}")
            _sync()
            t_dq += (perf_counter() - ta) * 1000.0

            tb = perf_counter()
            q_mat = torch.linalg.qr(u_hat, mode="reduced")[0] if use_qr else u_hat
            _sync()
            t_qr += (perf_counter() - tb) * 1000.0

        q_vram_bytes += int(q_mat.nelement() * q_mat.element_size() + mu.nelement() * mu.element_size())
        heads.append({"mu": mu, "Q": q_mat, "side": side, "dim": dim, "m": m, "codec": codec})

    _sync()
    tc = perf_counter()
    calibrators = []
    cal_vram_bytes = 0
    for cm, arrs in zip(header.get("calibrators", []), cal_arrays, strict=True):
        rtr = CompactINT8Router(
            router_type=str(cm["router_type"]),
            input_dim=int(cm["input_dim"]),
            router_dim=int(cm["router_dim"]),
            coord_seed=int(cm["coord_seed"]),
            centers_q=arrs["centers_q"],
            centers_sc=arrs["centers_sc"],
        )
        prep = rtr.prepare_gpu(device)
        slope_a = torch.as_tensor(arrs["slope_a"], device=device, dtype=torch.float32)
        intercept_b = torch.as_tensor(arrs["intercept_b"], device=device, dtype=torch.float32)
        sup_np = ScaleCalibratorParams.unpack_supported_bits(arrs["supported_bits"], int(cm["num_routes"]))
        sup_t = torch.as_tensor(sup_np, device=device, dtype=torch.uint8)
        cal_vram_bytes += int(
            prep["centers"].nelement() * 4 + slope_a.nelement() * 4 + intercept_b.nelement() * 4 + sup_t.nelement()
        )
        calibrators.append({
            "router": rtr,
            "prepared_router": prep,
            "slope_a": slope_a,
            "intercept_b": intercept_b,
            "supported": sup_t,
            "bypass_identity": bool(cm.get("bypass_identity", False)),
            "cal_mode": str(cm.get("cal_mode", "")),
        })
    _sync()
    t_cal_load = (perf_counter() - tc) * 1000.0

    return {
        "header": header,
        "heads": heads,
        "calibrators": calibrators,
        "cal_enabled": bool(header.get("cal_enabled", False) and len(calibrators) > 0),
        "load_ms": t_des + t_dq + t_qr + t_cal_load,
        "load_breakdown_ms": {
            "deserialize_ms": t_des,
            "dequant_dct_ms": t_dq,
            "qr_ms": t_qr,
            "cal_load_ms": t_cal_load,
        },
        "vram_bytes": q_vram_bytes + cal_vram_bytes,
    }


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 4.0) -> torch.Tensor:
    if sigma <= 0.0 or k_size <= 1:
        return maps
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float64)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = (k1 / k1.sum()).float()
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def mtop1p_score(maps: torch.Tensor, frac: float = 0.01) -> torch.Tensor:
    flat = maps.flatten(1)
    k = max(1, int(round(flat.shape[1] * frac)))
    return flat.topk(k, dim=1).values.mean(dim=1)


def score_single_scale_tokens(
    tokens: np.ndarray | torch.Tensor,
    head: dict,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Cancellation-free squared PCA residual map `(N, H_p, W_p)` matching `sc203_bplus`."""
    n_imgs, n_patches, dim = [int(s) for s in tokens.shape]
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    mu, q_mat, side, m = head["mu"], head["Q"], head["side"], head["m"]
    chunks = []
    for start in range(0, n_imgs, batch_size):
        raw_blk = tokens[start : start + batch_size]
        x = (
            raw_blk.to(device=device, dtype=torch.float32)
            if isinstance(raw_blk, torch.Tensor)
            else torch.as_tensor(np.asarray(raw_blk), device=device, dtype=torch.float32)
        ).reshape(-1, dim)
        z = x - mu
        if side == "top":
            if m == 0:
                err = z.square().sum(dim=-1)
            else:
                resid = z - (z @ q_mat) @ q_mat.T
                err = resid.square().sum(dim=-1)
        elif side == "minor":
            err = (z @ q_mat).square().sum(dim=-1) if m > 0 else torch.zeros(z.shape[0], device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown side: {side}")
        chunks.append(err.reshape(-1, side_p, side_p))
    return torch.cat(chunks, dim=0)


def fuse_native_scale_maps(
    native_maps_per_scale: list[torch.Tensor],
    weights: tuple[float, ...] | list[float] = (0.4, 0.6),
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SC203 downstream pipeline: bilinear -> 224x224 -> blur(k=3,sigma=4) -> 0.4/0.6 fuse -> top502."""
    fused = None
    for m_map, w in zip(native_maps_per_scale, weights, strict=True):
        up = F.interpolate(m_map.float().unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0 and blur_ksize > 1:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (float(w) * up) if fused is None else (fused + float(w) * up)
    assert fused is not None
    return mtop1p_score(fused, frac=0.01), fused


def score_sc3c_bank(
    tokens_per_scale: list[np.ndarray | torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
    precomputed_raw_maps: list[torch.Tensor] | None = None,
    precomputed_routes: list[torch.Tensor] | None = None,
    return_diagnostics: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict]:
    """Score multi-scale tokens with loaded SC3C bank (exact SC203 B+ if `cal_enabled=False`)."""
    heads = loaded_bank["heads"]
    weights = loaded_bank["header"].get("sw", [0.4, 0.6])
    cal_enabled = loaded_bank["cal_enabled"]
    cals = loaded_bank["calibrators"]

    native_maps = []
    fb_fracs = []
    for s_idx, (tok, head) in enumerate(zip(tokens_per_scale, heads, strict=True)):
        raw_m = (
            precomputed_raw_maps[s_idx]
            if precomputed_raw_maps is not None
            else score_single_scale_tokens(tok, head, device, batch_size=batch_size)
        )
        if cal_enabled:
            cobj = cals[s_idx]
            if cobj["bypass_identity"]:
                cal_m, fb = apply_scale_calibrator(
                    raw_m,
                    torch.zeros_like(raw_m, dtype=torch.long),
                    cobj["slope_a"],
                    cobj["intercept_b"],
                    bypass_identity=True,
                )
            else:
                rids = (
                    precomputed_routes[s_idx]
                    if precomputed_routes is not None
                    else cobj["router"].route_tokens_3d(tok, device, image_batch=batch_size, prepared=cobj["prepared_router"])
                )
                cal_m, fb = apply_scale_calibrator(
                    raw_m,
                    rids,
                    cobj["slope_a"],
                    cobj["intercept_b"],
                    supported=cobj["supported"],
                    bypass_identity=False,
                )
            native_maps.append(cal_m)
            fb_fracs.append(fb)
        else:
            native_maps.append(raw_m)
            fb_fracs.append(0.0)

    img_scores, fused_maps = fuse_native_scale_maps(
        native_maps,
        weights=weights,
        out_size=out_size,
        blur_ksize=blur_ksize,
        blur_sigma=blur_sigma,
    )
    if return_diagnostics:
        return img_scores, fused_maps, {
            "test_fallback_token_frac_per_scale": fb_fracs,
            "test_fallback_token_frac_mean": float(np.mean(fb_fracs)) if fb_fracs else 0.0,
        }
    return img_scores, fused_maps
