"""Unified PCA subspace compression codec for SC203 B+ (INT8) and v3/B++ (2D-DCT Packed-INT4 + QR).

All six side/dtype representations ({top, minor, adaptive} x {fp16, int8, int4_raw, int4_dct})
share identical two-pass float64 PCA spectra, deterministic raw-byte serialization, load-time
reduced QR re-orthogonalization, and explicit cancellation-free residual scoring.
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

MAGIC = b"SC3B"
VALID_SIDES = ("top", "minor", "adaptive")
VALID_CODECS = ("fp16", "int8", "int4_raw", "int4_dct")
VALID_MINOR_STRATEGIES = ("contiguous", "strided")
VALID_ALLOC_MODES = ("equal", "rank_proportional")


@dataclass
class PCASpectrum:
    """Exact two-pass float64 PCA spectrum for one scale."""

    mu: torch.Tensor        # (D,) float32 on CPU
    evals: torch.Tensor     # (D,) float64 descending >= 0 on CPU
    evecs: torch.Tensor     # (D, D) float32 columns ordered by evals descending on CPU
    k_top: int              # smallest k with cumulative variance >= ev_threshold
    dim: int
    n_tokens: int
    ev_threshold: float

    @property
    def k_minor(self) -> int:
        return self.dim - self.k_top

    @property
    def adaptive_side(self) -> str:
        # Tie -> "top" (locked rule)
        return "top" if self.k_top <= self.k_minor else "minor"

    @property
    def adaptive_rank(self) -> int:
        return min(self.k_top, self.k_minor)


@dataclass(frozen=True)
class SubspaceCodecConfig:
    """Locked codec specification for H1, H2, and H4 experiments."""

    side_mode: str = "adaptive"            # top | minor | adaptive
    codec: str = "int4_dct"                # fp16 | int8 | int4_raw | int4_dct
    minor_strategy: str = "contiguous"     # contiguous | strided
    use_qr: bool = True                    # load-time reduced QR for all codecs
    budget_bytes: int | None = None        # None = full-rank H1; int = hard raw byte cap
    allocation_mode: str = "equal"         # equal (50/50) | rank_proportional (r392:r784)
    scale_weights: tuple[float, ...] = (0.4, 0.6)
    blur_sigma: float = 4.0                # matches SubspaceAD k=3, sigma=4.0 (0.0 disables)
    blur_ksize: int = 3

    def __post_init__(self) -> None:
        if self.side_mode not in VALID_SIDES:
            raise ValueError(f"Invalid side_mode: {self.side_mode}")
        if self.codec not in VALID_CODECS:
            raise ValueError(f"Invalid codec: {self.codec}")
        if self.minor_strategy not in VALID_MINOR_STRATEGIES:
            raise ValueError(f"Invalid minor_strategy: {self.minor_strategy}")
        if self.allocation_mode not in VALID_ALLOC_MODES:
            raise ValueError(f"Invalid allocation_mode: {self.allocation_mode}")


def fit_pca_spectrum(
    tokens: torch.Tensor,
    *,
    device: torch.device | None = None,
    ev_threshold: float = 0.99,
    chunk_size: int = 16384,
) -> PCASpectrum:
    """Exact two-pass float64 mean & sample covariance PCA over all build tokens."""
    if tokens.ndim == 3:
        flat = tokens.reshape(-1, tokens.shape[-1])
    elif tokens.ndim == 2:
        flat = tokens
    else:
        raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(tokens.shape)}")
    total_tokens, dim = int(flat.shape[0]), int(flat.shape[1])
    if total_tokens < 2:
        raise ValueError("PCA requires at least 2 tokens")

    work_dev = device if device is not None else flat.device
    mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        chunk = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64)
        mu += chunk.sum(dim=0)
    mu /= total_tokens

    cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        centered = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64) - mu
        cov += centered.T @ centered
    cov /= max(total_tokens - 1, 1)
    # Symmetrize numerically before eigh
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
    """Exact orthonormal DCT-II matrix C of shape (n, n) satisfying C^T C = C C^T = I_n."""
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
    """Symmetric per-column INT8 quantization in [-127, 127] with FP16 column scales."""
    x = matrix.float()
    if x.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=0) / 127.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q = (x / scales_eff[None, :]).round().clamp(-127, 127).to(torch.int8)
    return q.cpu().numpy(), scales_fp16.cpu().numpy()


def dequantize_int8_columns(q: np.ndarray, scales: np.ndarray, device: torch.device) -> torch.Tensor:
    q_t = torch.as_tensor(q, device=device, dtype=torch.float32)
    s_t = torch.as_tensor(scales, device=device, dtype=torch.float32)
    return q_t * s_t[None, :]


def quantize_pack_int4_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column signed INT4 in [-7, 7] packed 2 rows per uint8 byte."""
    x = matrix.float()
    dim, cols = int(x.shape[0]), int(x.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return np.zeros((packed_rows, 0), dtype=np.uint8), np.zeros((0,), dtype=np.float16)

    scales_f32 = (x.abs().amax(dim=0) / 7.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q_signed = (x / scales_eff[None, :]).round().clamp(-7, 7).to(torch.int16)
    # Shift [-7, 7] -> [1, 15] so nibble 0 is unused/padding and 8 represents exact 0
    q_u8 = (q_signed + 8).to(torch.uint8).cpu().numpy()
    if dim % 2 == 1:
        pad = np.full((1, cols), 8, dtype=np.uint8)
        q_u8 = np.concatenate([q_u8, pad], axis=0)
    low = q_u8[0::2, :] & 0x0F
    high = (q_u8[1::2, :] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_fp16.cpu().numpy())


def unpack_dequant_int4_columns(
    packed: np.ndarray,
    scales: np.ndarray,
    dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Unpack 2 rows per uint8 byte and dequantize signed [-7, 7] columns to FP32."""
    cols = int(packed.shape[1])
    if cols == 0:
        return torch.zeros((dim, 0), device=device, dtype=torch.float32)
    p = torch.as_tensor(packed, device=device, dtype=torch.uint8)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    # Interleave even and odd rows back to (2*packed_rows, cols)
    out = torch.empty((p.shape[0] * 2, cols), device=device, dtype=torch.float32)
    out[0::2, :] = low.float()
    out[1::2, :] = high.float()
    out = out[:dim, :]
    s_t = torch.as_tensor(scales, device=device, dtype=torch.float32)
    return out * s_t[None, :]


def bytes_per_column(dim: int, codec: str) -> int:
    """Exact raw uncompressed bytes per stored basis column (including per-column FP16 scale)."""
    if codec == "fp16":
        return 2 * dim
    if codec == "int8":
        return dim + 2  # dim int8 + 1 fp16 scale
    if codec in ("int4_raw", "int4_dct"):
        return ((dim + 1) // 2) + 2  # ceil(dim/2) uint8 + 1 fp16 scale
    raise ValueError(f"Unknown codec: {codec}")


def select_basis(
    spectrum: PCASpectrum,
    side_mode: str,
    *,
    max_cols: int | None = None,
    minor_strategy: str = "contiguous",
) -> tuple[str, torch.Tensor, int]:
    """Choose side BEFORE truncation, then select up to max_cols eigenvectors.

    Returns (chosen_side, U_selected (D, m) float32 CPU, full_rank_of_chosen_side).
    """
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
        return chosen, torch.zeros((dim, 0), dtype=torch.float32), full_m

    if chosen == "top":
        return chosen, spectrum.evecs[:, :m].contiguous(), full_m

    # chosen == "minor": complement indices are [k_top, dim - 1] (smallest eigenvalues at end)
    if minor_strategy == "contiguous":
        # Smallest m eigenvalues contiguous at the tail
        return chosen, spectrum.evecs[:, dim - m : dim].contiguous(), full_m
    if minor_strategy == "strided":
        if m == 1:
            idx = torch.tensor([dim - 1], dtype=torch.long)
        else:
            idx = torch.linspace(spectrum.k_top, dim - 1, m).round().long()
        return chosen, spectrum.evecs[:, idx].contiguous(), full_m
    raise ValueError(f"Invalid minor_strategy: {minor_strategy}")


def _encode_scale_payload(
    spectrum: PCASpectrum,
    side_mode: str,
    codec: str,
    *,
    max_cols: int | None = None,
    minor_strategy: str = "contiguous",
) -> tuple[dict, dict[str, np.ndarray], torch.Tensor]:
    """Encode a single scale into exact raw arrays and return true basis U_m for angle audit."""
    chosen_side, u_true, full_m = select_basis(
        spectrum, side_mode, max_cols=max_cols, minor_strategy=minor_strategy
    )
    dim, m = int(u_true.shape[0]), int(u_true.shape[1])
    mu_fp16 = np.ascontiguousarray(spectrum.mu.numpy().astype(np.float16))
    arrays: dict[str, np.ndarray] = {"mu": mu_fp16}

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
        raise ValueError(f"Invalid codec: {codec}")

    scale_meta = {
        "dim": dim,
        "m": m,
        "full_m": full_m,
        "k_top": spectrum.k_top,
        "side": chosen_side,
        "codec": codec,
        "arrays": {
            name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            for name, arr in arrays.items()
        },
    }
    return scale_meta, arrays, u_true


def serialize_class_bank(header: dict, ordered_arrays: list[np.ndarray]) -> bytes:
    """Deterministic raw uncompressed binary container: MAGIC(4) + HLEN(4) + JSON + raw arrays."""
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    chunks = [MAGIC, struct.pack("<I", len(header_bytes)), header_bytes]
    for arr in ordered_arrays:
        chunks.append(np.ascontiguousarray(arr).tobytes())
    return b"".join(chunks)


def deserialize_class_bank(payload: bytes) -> tuple[dict, list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Deserialize raw binary container back into (header, per_scale_arrays, extra_arrays)."""
    if len(payload) < 8 or payload[:4] != MAGIC:
        raise ValueError("Invalid SC3B class bank magic")
    hlen = struct.unpack("<I", payload[4:8])[0]
    offset = 8 + hlen
    if offset > len(payload):
        raise ValueError("Truncated SC3B header")
    header = json.loads(payload[8:offset].decode("utf-8"))

    scales_arrays: list[dict[str, np.ndarray]] = []
    for sm in header["scales"]:
        arr_dict: dict[str, np.ndarray] = {}
        for name in sorted(sm["arrays"].keys()):
            spec = sm["arrays"][name]
            nbytes = int(spec["nbytes"])
            raw = payload[offset : offset + nbytes]
            if len(raw) != nbytes:
                raise ValueError(f"Truncated array {name}")
            arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
            arr_dict[name] = arr
            offset += nbytes
        scales_arrays.append(arr_dict)

    extra_arrays: dict[str, np.ndarray] = {}
    for name in sorted(header.get("extra_arrays", {}).keys()):
        spec = header["extra_arrays"][name]
        nbytes = int(spec["nbytes"])
        raw = payload[offset : offset + nbytes]
        if len(raw) != nbytes:
            raise ValueError(f"Truncated extra array {name}")
        extra_arrays[name] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
        offset += nbytes

    if offset != len(payload):
        raise ValueError(f"Unexpected trailing bytes: {len(payload) - offset}")
    return header, scales_arrays, extra_arrays


def _estimate_fixed_overhead_bytes(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> int:
    """Measure exact overhead with m=0 columns (plus small margin for JSON digit width)."""
    scale_metas = []
    ordered = []
    for sp in spectra:
        sm, arrs, _ = _encode_scale_payload(
            sp, config.side_mode, config.codec, max_cols=0, minor_strategy=config.minor_strategy
        )
        scale_metas.append(sm)
        for name in sorted(arrs.keys()):
            ordered.append(arrs[name])

    extra_meta = {}
    if extra_arrays:
        for name in sorted(extra_arrays.keys()):
            arr = np.ascontiguousarray(extra_arrays[name])
            extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            ordered.append(arr)

    header = {
        "v": 1,
        "side_mode": config.side_mode,
        "codec": config.codec,
        "use_qr": config.use_qr,
        "minor_strategy": config.minor_strategy,
        "alloc": config.allocation_mode,
        "sw": list(config.scale_weights),
        "scales": scale_metas,
        "extra_arrays": extra_meta,
    }
    base_len = len(serialize_class_bank(header, ordered))
    # Reserve up to 32 bytes for larger integer strings in JSON (e.g., m=0 -> m=384, nbytes=0 -> 147456)
    return base_len + 32


def allocate_columns_for_budget(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[list[int], bool]:
    """Allocate per-scale column caps strictly under config.budget_bytes (raw uncompressed).

    Returns (max_cols_per_scale, feasible).
    """
    n_scales = len(spectra)
    full_ranks = [
        sp.k_top if (config.side_mode == "top" or (config.side_mode == "adaptive" and sp.adaptive_side == "top")) else sp.k_minor
        for sp in spectra
    ]
    if config.budget_bytes is None:
        return full_ranks, True

    overhead = _estimate_fixed_overhead_bytes(spectra, config, extra_arrays=extra_arrays)
    remaining = config.budget_bytes - overhead
    if remaining < 0:
        return [0] * n_scales, False

    if config.allocation_mode == "equal":
        weights = [1.0 / n_scales] * n_scales
    elif config.allocation_mode == "rank_proportional":
        r_sum = sum(max(1, r) for r in full_ranks)
        weights = [max(1, r) / r_sum for r in full_ranks]
    else:
        raise ValueError(f"Unknown allocation_mode: {config.allocation_mode}")

    caps = []
    for sp, w, fr in zip(spectra, weights, full_ranks, strict=True):
        bpc = bytes_per_column(sp.dim, config.codec)
        alloc_b = int(math.floor(remaining * w))
        caps.append(min(fr, max(0, alloc_b // bpc)))
    return caps, True


def encode_class_bank(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
    extra_meta_fields: dict | None = None,
) -> dict:
    """Encode multi-scale PCA spectra under config and verify exact raw byte feasibility."""
    caps, alloc_ok = allocate_columns_for_budget(spectra, config, extra_arrays=extra_arrays)

    def _pack_with_caps(cur_caps: list[int]) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas = []
        ordered = []
        true_bases = []
        for sp, cap in zip(spectra, cur_caps, strict=True):
            sm, arrs, u_true = _encode_scale_payload(
                sp, config.side_mode, config.codec, max_cols=cap, minor_strategy=config.minor_strategy
            )
            scale_metas.append(sm)
            true_bases.append(u_true)
            for name in sorted(arrs.keys()):
                ordered.append(arrs[name])

        extra_meta = {}
        if extra_arrays:
            for name in sorted(extra_arrays.keys()):
                arr = np.ascontiguousarray(extra_arrays[name])
                extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                ordered.append(arr)

        header = {
            "v": 1,
            "side_mode": config.side_mode,
            "codec": config.codec,
            "use_qr": config.use_qr,
            "minor_strategy": config.minor_strategy,
            "alloc": config.allocation_mode,
            "sw": list(config.scale_weights),
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        if extra_meta_fields:
            header["meta"] = extra_meta_fields
        raw_bytes = serialize_class_bank(header, ordered)
        return raw_bytes, header, true_bases

    raw_bytes, header, true_bases = _pack_with_caps(caps)
    feasible = alloc_ok

    # Strictly enforce budget_bytes down to the exact serialized byte
    if config.budget_bytes is not None and len(raw_bytes) > config.budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > config.budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header, true_bases = _pack_with_caps(cur_caps)
        feasible = len(raw_bytes) <= config.budget_bytes

    zip_bytes = len(zlib.compress(raw_bytes, level=6))
    basis_only_bytes = sum(
        int(sm["arrays"]["basis"]["nbytes"]) for sm in header["scales"]
    )
    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": zip_bytes,
        "basis_only_bytes": basis_only_bytes,
        "feasible": bool(feasible),
        "payload_sha256": sha256(raw_bytes).hexdigest(),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
    }


def principal_angle_sin_max(u_true: torch.Tensor, q_hat: torch.Tensor) -> float:
    """Compute exact largest principal angle sin(theta_max) = ||Q - U (U^T Q)||_2 (cancellation-free)."""
    if u_true.shape[1] == 0 or q_hat.shape[1] == 0:
        return 0.0 if (u_true.shape[1] == 0 and q_hat.shape[1] == 0) else 1.0
    u, _ = torch.linalg.qr(u_true.to(device=q_hat.device, dtype=torch.float64), mode="reduced")
    q, _ = torch.linalg.qr(q_hat.to(dtype=torch.float64), mode="reduced")
    # Exact sine of largest principal angle without sqrt(1 - cos^2) precision loss near 0
    diff = q - u @ (u.T @ q)
    sv = torch.linalg.svdvals(diff)
    return float(sv.max().clamp(0.0, 1.0).item())


def load_class_bank(
    payload: bytes,
    device: torch.device,
    *,
    true_bases: list[torch.Tensor] | None = None,
    compute_diagnostics: bool = True,
) -> dict:
    """Deserialize bank, dequantize, undo left DCT if applicable, and run load-time reduced QR.

    Timing (`load_ms` and `load_breakdown_ms`) strictly measures deserialize + dequant/DCT + QR
    and EXCLUDES diagnostic Gram/principal-angle verification overhead.
    """
    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    _sync()
    t_des_0 = perf_counter()
    header, scales_arrays, extra_arrays = deserialize_class_bank(payload)
    use_qr = bool(header.get("use_qr", True))
    deserialize_ms = (perf_counter() - t_des_0) * 1000.0

    heads = []
    diagnostics = []
    q_vram_bytes = 0
    dequant_dct_ms = 0.0
    qr_ms = 0.0

    for idx, (sm, arrs) in enumerate(zip(header["scales"], scales_arrays, strict=True)):
        dim = int(sm["dim"])
        m = int(sm["m"])
        codec = str(sm["codec"])
        side = str(sm["side"])

        _sync()
        t_dq_0 = perf_counter()
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)

        if m == 0:
            q_mat = torch.zeros((dim, 0), device=device, dtype=torch.float32)
            _sync()
            dequant_dct_ms += (perf_counter() - t_dq_0) * 1000.0
            eff_rank = 0
            ortho_err = 0.0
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
                # Undo ONLY left C_D^T; right C_m^T leaves span(U) strictly invariant!
                u_hat = c_d.T @ v_hat
            else:
                raise ValueError(f"Unknown codec: {codec}")
            _sync()
            dequant_dct_ms += (perf_counter() - t_dq_0) * 1000.0

            t_qr_0 = perf_counter()
            if use_qr:
                q_mat, r_mat = torch.linalg.qr(u_hat, mode="reduced")
            else:
                q_mat, r_mat = u_hat, None
            _sync()
            qr_ms += (perf_counter() - t_qr_0) * 1000.0

            if compute_diagnostics:
                if use_qr and r_mat is not None:
                    diag_r = torch.diagonal(r_mat).abs()
                    tol = max(dim, m) * torch.finfo(torch.float32).eps * float(diag_r.max().item() if diag_r.numel() else 1.0)
                    eff_rank = int((diag_r > tol).sum().item())
                else:
                    eff_rank = int(torch.linalg.matrix_rank(q_mat).item())
                gram = q_mat.T @ q_mat
                eye = torch.eye(m, device=device, dtype=torch.float32)
                ortho_err = float(torch.linalg.norm(gram - eye, ord="fro").item())
            else:
                eff_rank = m
                ortho_err = 0.0

        q_vram_bytes += int(q_mat.nelement() * q_mat.element_size() + mu.nelement() * mu.element_size())
        sin_max = (
            principal_angle_sin_max(true_bases[idx], q_mat)
            if (compute_diagnostics and true_bases is not None)
            else None
        )
        heads.append({"mu": mu, "Q": q_mat, "side": side, "dim": dim, "m": m, "codec": codec})
        diagnostics.append({
            "scale_idx": idx,
            "side": side,
            "m": m,
            "full_m": int(sm["full_m"]),
            "eff_rank": eff_rank,
            "rank_deficient": eff_rank < m,
            "orthonorm_fro_err": ortho_err,
            "sin_theta_max": sin_max,
        })

    load_ms = deserialize_ms + dequant_dct_ms + qr_ms
    return {
        "header": header,
        "heads": heads,
        "extra_arrays": extra_arrays,
        "load_ms": load_ms,
        "load_breakdown_ms": {
            "deserialize_ms": deserialize_ms,
            "dequant_dct_ms": dequant_dct_ms,
            "qr_ms": qr_ms,
            "total_ms": load_ms,
        },
        "q_vram_bytes": q_vram_bytes,
        "diagnostics": diagnostics,
    }


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 4.0) -> torch.Tensor:
    """Exact 2D separable Gaussian blur on GPU/CPU (matching SubspaceAD k=3, sigma=4.0)."""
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
    tokens: torch.Tensor,
    head: dict,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute exact per-patch squared residual map (N, H_p, W_p) with no catastrophic cancellation."""
    n_imgs, n_patches, dim = tokens.shape
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    mu = head["mu"]
    q_mat = head["Q"]
    side = head["side"]
    m = head["m"]

    out_chunks = []
    for start in range(0, n_imgs, batch_size):
        x = tokens[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        z = x - mu
        if side == "top":
            if m == 0:
                err = z.square().sum(dim=-1)
            else:
                # Explicit residual ||z - (z Q) Q^T||^2 avoids catastrophic cancellation
                proj = z @ q_mat
                resid = z - (proj @ q_mat.T)
                err = resid.square().sum(dim=-1)
        elif side == "minor":
            if m == 0:
                err = torch.zeros(z.shape[0], device=device, dtype=torch.float32)
            else:
                proj = z @ q_mat
                err = proj.square().sum(dim=-1)
        else:
            raise ValueError(f"Unknown side: {side}")
        out_chunks.append(err.reshape(-1, side_p, side_p))
    return torch.cat(out_chunks, dim=0)


def score_multiscale_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score multi-scale tokens with loaded bank and return (image_scores, anomaly_maps)."""
    heads = loaded_bank["heads"]
    weights = loaded_bank["header"].get("sw", [0.4, 0.6] if len(heads) == 2 else [1.0 / len(heads)] * len(heads))
    if len(heads) != len(tokens_per_scale):
        raise ValueError("Mismatch between bank scales and supplied tokens")

    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        raw_map = score_single_scale_tokens(tok, head, device, batch_size=batch_size)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)

    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused
