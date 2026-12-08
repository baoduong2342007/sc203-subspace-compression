"""Byte-exact Table 8 external baselines for SC203 Stage 8 (strictly additive).

Implements equal-byte, same-feature comparators outside the SC3B subspace family:
  1. Coreset + INT8 (`S8CI`) and unbudgeted Coreset FP16 (`S8CF`): greedy k-center
     coreset on shared DINOv2 build-normal patch tokens, symmetric per-vector INT8
     with FP16 scale, exact chunked 1-NN scoring from deserialized artifacts.
  2. Coreset + PQ (`S8PQ`): shared greedy k-center ordering prefix, per-scale
     M-subvector FP16 codebooks (K in {16, 32, 64}), tight bit-packed codes
     (ceil(M * log2(K) / 8) bytes/vector), exact chunked ADC scan from deserialized
     artifacts.
  3. Random Projection PCA (`S8RP`, Ding & Kolaczyk 2013 style): deterministic
     seed-generated orthonormal projection P (0 stored bytes for P), float64 PCA
     residual inside the projected space, exact byte-budgeted container.
  4. Single-Scale Subspace (`392`-only / `784`-only) and Two-Scale FP16 Subspace
     helpers delegating directly to the locked `subspace_codec.py` (SC3B).

All baselines share identical preprocessing, upsampling (224x224 bilinear),
Gaussian smoothing (k=3, sigma=4.0), scale fusion (0.4 / 0.6 for two-scale,
1.0 for single-scale), and mtop1p image scoring with locked SC203 B+/v3.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
import struct
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    score_multiscale_bank,
)

MAGIC_CORESET_INT8 = b"S8CI"
MAGIC_CORESET_FP16 = b"S8CF"
MAGIC_CORESET_PQ = b"S8PQ"
MAGIC_RP_PCA = b"S8RP"
MAGIC_MEAN_ONLY = b"S8M0"
MAGIC_DIAG_LW = b"S8DG"
MAGIC_MAHAL_LW = b"S8MH"
MAGIC_WEIGHTED_MINOR = b"S8WM"


# ---------------------------------------------------------------------------
# Generic deterministic binary container helpers (strict raw byte accounting)
# ---------------------------------------------------------------------------


def _serialize_s8_container(magic: bytes, header: dict[str, Any], ordered_arrays: list[np.ndarray]) -> bytes:
    if len(magic) != 4:
        raise ValueError(f"Magic must be 4 bytes, got {magic!r}")
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    chunks = [magic, struct.pack("<I", len(header_bytes)), header_bytes]
    for arr in ordered_arrays:
        chunks.append(np.ascontiguousarray(arr).tobytes())
    return b"".join(chunks)


def _deserialize_s8_container(payload: bytes, expected_magic: bytes) -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    if len(payload) < 8 or payload[:4] != expected_magic:
        raise ValueError(f"Invalid magic: expected {expected_magic!r}, got {payload[:4]!r}")
    hlen = struct.unpack("<I", payload[4:8])[0]
    offset = 8 + hlen
    if offset > len(payload):
        raise ValueError("Truncated container header")
    header = json.loads(payload[8:offset].decode("utf-8"))
    scales_arrays: list[dict[str, np.ndarray]] = []
    for sm in header["scales"]:
        arr_dict: dict[str, np.ndarray] = {}
        for name in sorted(sm["arrays"].keys()):
            spec = sm["arrays"][name]
            nbytes = int(spec["nbytes"])
            raw = payload[offset : offset + nbytes]
            if len(raw) != nbytes:
                raise ValueError(f"Truncated array {name}: expected {nbytes}, got {len(raw)}")
            arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
            arr_dict[name] = arr
            offset += nbytes
        scales_arrays.append(arr_dict)
    if offset != len(payload):
        raise ValueError(f"Unexpected trailing bytes: {len(payload) - offset}")
    return header, scales_arrays


def _flatten_tokens(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim == 3:
        return tokens.reshape(-1, tokens.shape[-1])
    if tokens.ndim == 2:
        return tokens
    raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(tokens.shape)}")


# ---------------------------------------------------------------------------
# Deterministic Greedy k-Center Coreset (shared ordering for INT8 & PQ)
# ---------------------------------------------------------------------------


@torch.no_grad()
def greedy_kcenter_coreset_indices(
    tokens: torch.Tensor,
    max_select: int,
    *,
    device: torch.device,
    proj_dim: int = 128,
    max_pool: int = 131_072,
    seed: int = 20308,
    chunk_size: int = 32_768,
) -> tuple[np.ndarray, dict[str, int]]:
    """Deterministic greedy k-center coreset ordering on patch tokens.

    For very large pools (e.g. 784x784 build tokens > 131k patches), deterministically
    subsamples `max_pool` candidate tokens first (logging exact pool/candidate counts),
    applies a fixed-seed Johnson-Lindenstrauss projection to `proj_dim` (PatchCore-style)
    strictly for coreset selection speed, and returns exact indices into the flattened
    original `tokens` tensor.
    """
    flat = _flatten_tokens(tokens)
    n_total, dim = int(flat.shape[0]), int(flat.shape[1])
    if n_total == 0 or max_select <= 0:
        return np.zeros((0,), dtype=np.int64), {"n_total": n_total, "n_pool": 0, "n_selected": 0}

    rng = np.random.default_rng(seed)
    if n_total > max_pool:
        pool_idx = np.sort(rng.choice(n_total, size=max_pool, replace=False)).astype(np.int64)
    else:
        pool_idx = np.arange(n_total, dtype=np.int64)
    n_pool = int(pool_idx.shape[0])
    k_sel = min(int(max_select), n_pool)

    # Project pool tokens in chunks to `proj_dim` on `device` (FP32)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 17)
    use_proj = 0 < proj_dim < dim
    if use_proj:
        rp = torch.randn((dim, proj_dim), generator=gen, dtype=torch.float32) / math.sqrt(float(proj_dim))
        rp = rp.to(device=device)
        p_dim = proj_dim
    else:
        rp = None
        p_dim = dim

    proj_feats = torch.empty((n_pool, p_dim), device=device, dtype=torch.float32)
    for start in range(0, n_pool, chunk_size):
        end = min(start + chunk_size, n_pool)
        idx_t = torch.as_tensor(pool_idx[start:end], dtype=torch.long)
        x = flat[idx_t].to(device=device, dtype=torch.float32)
        proj_feats[start:end] = (x @ rp) if rp is not None else x

    norms_sq = (proj_feats * proj_feats).sum(dim=1)
    # Deterministic start: token closest to the pool mean
    mean_v = proj_feats.mean(dim=0, keepdim=True)
    d0 = ((proj_feats - mean_v) ** 2).sum(dim=1)
    first = int(torch.argmin(d0).item())

    selected_local = np.empty((k_sel,), dtype=np.int64)
    selected_local[0] = first
    min_dist_sq = torch.full((n_pool,), float("inf"), device=device, dtype=torch.float32)

    cur = first
    for step in range(k_sel):
        selected_local[step] = cur
        c_vec = proj_feats[cur]
        c_norm = norms_sq[cur]
        dist_sq = (norms_sq + c_norm - 2.0 * (proj_feats @ c_vec)).clamp_min(0.0)
        min_dist_sq = torch.minimum(min_dist_sq, dist_sq)
        min_dist_sq[cur] = -1.0
        if step + 1 < k_sel:
            cur = int(torch.argmax(min_dist_sq).item())

    selected_global = pool_idx[selected_local]
    return selected_global, {"n_total": n_total, "n_pool": n_pool, "n_selected": int(k_sel)}


# ---------------------------------------------------------------------------
# Coreset + INT8 (and unbudgeted FP16) Bank
# ---------------------------------------------------------------------------


def quantize_int8_rows(vectors: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-vector INT8 in [-127, 127] with FP16 per-vector scale."""
    x = vectors.float()
    if x.shape[0] == 0:
        return np.zeros((0, x.shape[1]), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=1) / 127.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q = (x / scales_eff[:, None]).round().clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(scales_fp16.cpu().numpy())


def encode_coreset_int8_bank(
    ordered_bank_tokens: list[torch.Tensor],
    *,
    budget_bytes: int | None,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    codec: str = "int8",
    pool_meta: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Serialize multi-scale Coreset bank (INT8 budgeted or FP16 full) under strict raw byte cap."""
    if codec not in ("int8", "fp16"):
        raise ValueError(f"Unsupported coreset codec: {codec}")
    magic = MAGIC_CORESET_INT8 if codec == "int8" else MAGIC_CORESET_FP16
    n_scales = len(ordered_bank_tokens)
    dims = [int(t.shape[1]) for t in ordered_bank_tokens]
    avail = [int(t.shape[0]) for t in ordered_bank_tokens]

    def _pack_counts(counts: list[int]) -> tuple[bytes, dict[str, Any]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        for s_idx, (tok, n_keep) in enumerate(zip(ordered_bank_tokens, counts, strict=True)):
            sub = tok[:n_keep]
            dim = int(sub.shape[1])
            arrs: dict[str, np.ndarray] = {}
            if codec == "int8":
                q, sc = quantize_int8_rows(sub)
                arrs["codes"] = q
                arrs["scales"] = sc
            else:
                arrs["vectors"] = np.ascontiguousarray(sub.detach().cpu().numpy().astype(np.float16))
            sm: dict[str, Any] = {
                "dim": dim,
                "n": int(n_keep),
                "codec": codec,
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            if pool_meta is not None:
                sm["pool_meta"] = pool_meta[s_idx]
            scale_metas.append(sm)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])
        header = {
            "v": 1,
            "kind": f"coreset_{codec}",
            "sw": list(scale_weights),
            "scales": scale_metas,
        }
        return _serialize_s8_container(magic, header, ordered_arrs), header

    if budget_bytes is None:
        counts = list(avail)
        payload, header = _pack_counts(counts)
        feasible = True
    else:
        # Exact overhead measurement with n=0 + small digit margin
        base_payload, _ = _pack_counts([0] * n_scales)
        overhead = len(base_payload) + 32
        rem = budget_bytes - overhead
        if rem < 0:
            counts = [0] * n_scales
            payload, header = _pack_counts(counts)
            feasible = False
        else:
            per_scale_b = rem / float(n_scales)
            counts = []
            for d, av in zip(dims, avail, strict=True):
                bpv = (d + 2) if codec == "int8" else (2 * d)
                counts.append(min(av, max(0, int(math.floor(per_scale_b / bpv)))))
            payload, header = _pack_counts(counts)
            # Tighten or top-up to exact byte boundary
            while len(payload) > budget_bytes and any(c > 0 for c in counts):
                idx = int(np.argmax(counts))
                counts[idx] -= 1
                payload, header = _pack_counts(counts)
            # Try topping up if conservative overhead left room for +1 vector
            improved = True
            while improved:
                improved = False
                for idx in range(n_scales):
                    if counts[idx] < avail[idx]:
                        cand = list(counts)
                        cand[idx] += 1
                        cand_payload, cand_header = _pack_counts(cand)
                        if len(cand_payload) <= budget_bytes:
                            counts, payload, header = cand, cand_payload, cand_header
                            improved = True
            feasible = len(payload) <= budget_bytes

    return {
        "payload": payload,
        "header": header,
        "raw_bytes": len(payload),
        "slack_bytes": (int(budget_bytes) - len(payload)) if budget_bytes is not None else 0,
        "feasible": bool(feasible),
        "counts_per_scale": counts,
        "payload_sha256": sha256(payload).hexdigest(),
    }


def load_coreset_bank(payload: bytes, device: torch.device) -> dict[str, Any]:
    """Deserialize Coreset INT8 or FP16 container into GPU/CPU FP32 bank tensors."""
    magic = payload[:4]
    if magic not in (MAGIC_CORESET_INT8, MAGIC_CORESET_FP16):
        raise ValueError(f"Unsupported coreset magic: {magic!r}")
    t0 = perf_counter()
    header, scales_arrays = _deserialize_s8_container(payload, magic)
    heads: list[dict[str, Any]] = []
    vram_bytes = 0
    for sm, arrs in zip(header["scales"], scales_arrays, strict=True):
        codec = str(sm["codec"])
        if codec == "int8":
            q = torch.as_tensor(arrs["codes"], device=device, dtype=torch.float32)
            sc = torch.as_tensor(arrs["scales"], device=device, dtype=torch.float32)
            bank = q * sc[:, None]
        else:
            bank = torch.as_tensor(arrs["vectors"], device=device, dtype=torch.float32)
        bank_norm_sq = (bank * bank).sum(dim=1)
        vram_bytes += int(bank.nelement() * bank.element_size() + bank_norm_sq.nelement() * bank_norm_sq.element_size())
        heads.append({"bank": bank, "bank_norm_sq": bank_norm_sq, "dim": int(sm["dim"]), "n": int(sm["n"])})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_ms = (perf_counter() - t0) * 1000.0
    return {"header": header, "heads": heads, "load_ms": load_ms, "vram_bytes": vram_bytes}


@torch.no_grad()
def _score_single_scale_1nn_exact(
    tokens: torch.Tensor,
    head: dict[str, Any],
    device: torch.device,
    *,
    query_chunk: int = 8192,
    bank_chunk: int = 8192,
) -> torch.Tensor:
    """Chunked exact 1-NN Euclidean distance map (N, H_p, W_p) in FP32."""
    n_imgs, n_patches, dim = tokens.shape
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    bank = head["bank"]
    bank_norm_sq = head["bank_norm_sq"]
    n_bank = int(bank.shape[0])
    flat = tokens.reshape(-1, dim)
    n_q = int(flat.shape[0])
    if n_bank == 0:
        return torch.zeros((n_imgs, side_p, side_p), device=device, dtype=torch.float32)

    out = torch.empty((n_q,), device=device, dtype=torch.float32)
    for qs in range(0, n_q, query_chunk):
        qe = min(qs + query_chunk, n_q)
        q = flat[qs:qe].to(device=device, dtype=torch.float32)
        q_norm_sq = (q * q).sum(dim=1, keepdim=True)
        min_d2 = torch.full((qe - qs,), float("inf"), device=device, dtype=torch.float32)
        for bs in range(0, n_bank, bank_chunk):
            be = min(bs + bank_chunk, n_bank)
            b = bank[bs:be]
            bn = bank_norm_sq[bs:be]
            d2 = (q_norm_sq + bn[None, :] - 2.0 * (q @ b.T)).clamp_min(0.0)
            min_d2 = torch.minimum(min_d2, d2.amin(dim=1))
        out[qs:qe] = torch.sqrt(min_d2)
    return out.reshape(n_imgs, side_p, side_p)


@torch.no_grad()
def score_coreset_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict[str, Any],
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    query_chunk: int = 8192,
    bank_chunk: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    weights = loaded_bank["header"].get("sw", [0.4, 0.6] if len(heads) == 2 else [1.0 / len(heads)] * len(heads))
    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        raw_map = _score_single_scale_1nn_exact(tok, head, device, query_chunk=query_chunk, bank_chunk=bank_chunk)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused


# ---------------------------------------------------------------------------
# Bit-Packing for Product Quantization (K in {16, 32, 64, 256} -> b in {4,5,6,8})
# ---------------------------------------------------------------------------


def pq_packed_row_bytes(m_sub: int, k_centroids: int) -> int:
    bits = int(round(math.log2(k_centroids)))
    if (1 << bits) != k_centroids or bits not in (4, 5, 6, 8):
        raise ValueError(f"k_centroids must be in {{16, 32, 64, 256}}, got {k_centroids}")
    return (m_sub * bits + 7) // 8


def pack_pq_codes(codes: np.ndarray, k_centroids: int) -> np.ndarray:
    """Tightly pack (N, M) integer codes in [0, K-1] into (N, ceil(M*b/8)) uint8 bytes."""
    codes_u8 = np.asarray(codes, dtype=np.uint8)
    n, m_sub = codes_u8.shape
    bits = int(round(math.log2(k_centroids)))
    row_bytes = pq_packed_row_bytes(m_sub, k_centroids)
    if n == 0:
        return np.zeros((0, row_bytes), dtype=np.uint8)
    if bits == 8:
        return np.ascontiguousarray(codes_u8)
    if bits == 4:
        if m_sub % 2 == 1:
            pad = np.zeros((n, 1), dtype=np.uint8)
            codes_u8 = np.concatenate([codes_u8, pad], axis=1)
        packed = (codes_u8[:, 0::2] & 0x0F) | ((codes_u8[:, 1::2] & 0x0F) << 4)
        return np.ascontiguousarray(packed.astype(np.uint8))

    # General exact bit-stream packing (b=5 or b=6) via np.unpackbits / np.packbits
    # Extract lowest `bits` bits (LSB-first) for every code entry -> (N, M * bits)
    shifts = np.arange(bits, dtype=np.uint8)[None, None, :]
    bit_mat = ((codes_u8[:, :, None] >> shifts) & 1).reshape(n, m_sub * bits)
    pad_bits = row_bytes * 8 - (m_sub * bits)
    if pad_bits > 0:
        bit_mat = np.concatenate([bit_mat, np.zeros((n, pad_bits), dtype=np.uint8)], axis=1)
    packed = np.packbits(bit_mat, axis=1, bitorder="little")
    return np.ascontiguousarray(packed.astype(np.uint8))


def unpack_pq_codes(packed: np.ndarray, m_sub: int, k_centroids: int) -> np.ndarray:
    """Exact inverse of `pack_pq_codes`: returns (N, M) uint8 codes in [0, K-1]."""
    p = np.asarray(packed, dtype=np.uint8)
    n = p.shape[0]
    bits = int(round(math.log2(k_centroids)))
    if n == 0:
        return np.zeros((0, m_sub), dtype=np.uint8)
    if bits == 8:
        return np.ascontiguousarray(p[:, :m_sub])
    if bits == 4:
        out = np.empty((n, p.shape[1] * 2), dtype=np.uint8)
        out[:, 0::2] = p & 0x0F
        out[:, 1::2] = (p >> 4) & 0x0F
        return np.ascontiguousarray(out[:, :m_sub])

    bit_mat = np.unpackbits(p, axis=1, bitorder="little")[:, : m_sub * bits]
    bit_mat = bit_mat.reshape(n, m_sub, bits).astype(np.uint16)
    weights = (1 << np.arange(bits, dtype=np.uint16))[None, None, :]
    codes = (bit_mat * weights).sum(axis=2).astype(np.uint8)
    return np.ascontiguousarray(codes)


# ---------------------------------------------------------------------------
# Deterministic Vectorized PQ Codebook Training & Exact ADC Scoring
# ---------------------------------------------------------------------------


@torch.no_grad()
def _fit_pq_single_scale(
    vectors: torch.Tensor,
    *,
    m_sub: int,
    k_centroids: int,
    device: torch.device,
    n_iters: int = 20,
    seed: int = 20308,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit M independent K-means++ codebooks on (N, D) vectors -> (codebooks fp16, codes uint8)."""
    n, dim = int(vectors.shape[0]), int(vectors.shape[1])
    if dim % m_sub != 0:
        raise ValueError(f"dim={dim} not divisible by m_sub={m_sub}")
    d_sub = dim // m_sub
    if n == 0:
        return (
            np.zeros((m_sub, k_centroids, d_sub), dtype=np.float16),
            np.zeros((0, m_sub), dtype=np.uint8),
        )

    x = vectors.to(device=device, dtype=torch.float32).reshape(n, m_sub, d_sub)
    # Deterministic K-means++ init per subspace (vectorized across N, loop over M & K)
    rng = np.random.default_rng(seed)
    centroids = torch.empty((m_sub, k_centroids, d_sub), device=device, dtype=torch.float32)

    for m in range(m_sub):
        xm = x[:, m, :]  # (N, d_sub)
        xm_n2 = (xm * xm).sum(dim=1)
        if n <= k_centroids:
            idx0 = np.arange(k_centroids) % n
            centroids[m] = xm[torch.as_tensor(idx0, device=device, dtype=torch.long)]
            continue
        first = int(rng.integers(0, n))
        chosen = [first]
        c0 = xm[first]
        min_d2 = (xm_n2 + (c0 * c0).sum() - 2.0 * (xm @ c0)).clamp_min(0.0)
        for _ in range(1, k_centroids):
            probs_np = min_d2.cpu().numpy().astype(np.float64)
            s_p = probs_np.sum()
            if s_p <= 1e-12 or not np.isfinite(s_p):
                nxt = int(rng.integers(0, n))
            else:
                probs_np /= s_p
                nxt = int(rng.choice(n, p=probs_np))
            chosen.append(nxt)
            cn = xm[nxt]
            d2 = (xm_n2 + (cn * cn).sum() - 2.0 * (xm @ cn)).clamp_min(0.0)
            min_d2 = torch.minimum(min_d2, d2)
        centroids[m] = xm[torch.as_tensor(chosen, device=device, dtype=torch.long)]

    # Vectorized Lloyd iterations across all M subspaces simultaneously
    # x_mnd: (M, N, d_sub), centroids: (M, K, d_sub)
    x_mnd = x.permute(1, 0, 2).contiguous()
    x_n2 = (x_mnd * x_mnd).sum(dim=2, keepdim=True)  # (M, N, 1)
    codes = torch.zeros((m_sub, n), device=device, dtype=torch.long)

    for _ in range(n_iters):
        c_n2 = (centroids * centroids).sum(dim=2).unsqueeze(1)  # (M, 1, K)
        # Batched matmul: (M, N, d_sub) @ (M, d_sub, K) -> (M, N, K)
        d2 = (x_n2 + c_n2 - 2.0 * torch.bmm(x_mnd, centroids.transpose(1, 2))).clamp_min(0.0)
        new_codes = torch.argmin(d2, dim=2)  # (M, N)
        if torch.equal(new_codes, codes):
            break
        codes = new_codes
        # Update centroids
        new_c = torch.zeros_like(centroids)
        counts = torch.zeros((m_sub, k_centroids), device=device, dtype=torch.float32)
        idx_exp = codes.unsqueeze(2).expand(m_sub, n, d_sub)
        new_c.scatter_add_(1, idx_exp, x_mnd)
        counts.scatter_add_(1, codes, torch.ones((m_sub, n), device=device, dtype=torch.float32))
        nonempty = counts > 0
        centroids = torch.where(
            nonempty.unsqueeze(2),
            new_c / counts.clamp_min(1.0).unsqueeze(2),
            centroids,
        )

    # Quantize codebooks to FP16 first, then re-assign codes to the EXACT FP16 codebooks
    cb_fp16 = centroids.to(torch.float16)
    cb_eff = cb_fp16.float()
    c_n2 = (cb_eff * cb_eff).sum(dim=2).unsqueeze(1)
    d2 = (x_n2 + c_n2 - 2.0 * torch.bmm(x_mnd, cb_eff.transpose(1, 2))).clamp_min(0.0)
    final_codes = torch.argmin(d2, dim=2).T.contiguous()  # (N, M)

    return (
        np.ascontiguousarray(cb_fp16.cpu().numpy()),
        np.ascontiguousarray(final_codes.to(torch.uint8).cpu().numpy()),
    )


def encode_coreset_pq_bank(
    ordered_bank_tokens: list[torch.Tensor],
    *,
    budget_bytes: int,
    m_sub: int = 32,
    k_centroids: int = 16,
    device: torch.device,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    n_iters: int = 20,
    seed: int = 20308,
    pool_meta: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Fit and serialize a strictly byte-budgeted multi-scale Coreset + PQ bank (`S8PQ`)."""
    n_scales = len(ordered_bank_tokens)
    dims = [int(t.shape[1]) for t in ordered_bank_tokens]
    avail = [int(t.shape[0]) for t in ordered_bank_tokens]
    m_list = [m_sub if (d % m_sub == 0) else max(1, d // 24) for d in dims]
    for d, m_s in zip(dims, m_list, strict=True):
        if d % m_s != 0:
            raise ValueError(f"dim={d} not divisible by m_sub={m_s}")

    def _estimate_fixed_with_codebooks() -> int:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        for s_idx, (d, m_s) in enumerate(zip(dims, m_list, strict=True)):
            cb = np.zeros((m_s, k_centroids, d // m_s), dtype=np.float16)
            pk = np.zeros((0, pq_packed_row_bytes(m_s, k_centroids)), dtype=np.uint8)
            arrs = {"codebooks": cb, "codes": pk}
            sm: dict[str, Any] = {
                "dim": d,
                "m_sub": m_s,
                "k": int(k_centroids),
                "n": 0,
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            if pool_meta is not None:
                sm["pool_meta"] = pool_meta[s_idx]
            scale_metas.append(sm)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])
        header = {"v": 1, "kind": "coreset_pq", "sw": list(scale_weights), "scales": scale_metas}
        return len(_serialize_s8_container(MAGIC_CORESET_PQ, header, ordered_arrs)) + 32

    overhead = _estimate_fixed_with_codebooks()
    rem = budget_bytes - overhead
    if rem < 0:
        counts = [0] * n_scales
    else:
        per_scale_b = rem / float(n_scales)
        counts = []
        for av, m_s in zip(avail, m_list, strict=True):
            bpv = pq_packed_row_bytes(m_s, k_centroids)
            counts.append(min(av, max(0, int(math.floor(per_scale_b / bpv)))))

    # Fit codebooks ONCE on the selected prefix per scale
    fitted: list[tuple[np.ndarray, np.ndarray]] = []
    for s_idx, (tok, n_keep, m_s) in enumerate(zip(ordered_bank_tokens, counts, m_list, strict=True)):
        cb_fp16, codes_u8 = _fit_pq_single_scale(
            tok[:n_keep],
            m_sub=m_s,
            k_centroids=k_centroids,
            device=device,
            n_iters=n_iters,
            seed=seed + 101 * s_idx,
        )
        fitted.append((cb_fp16, codes_u8))

    def _pack_fitted(cur_counts: list[int]) -> tuple[bytes, dict[str, Any]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        for s_idx, (d, m_s, n_keep, (cb_fp16, codes_u8)) in enumerate(
            zip(dims, m_list, cur_counts, fitted, strict=True)
        ):
            pk = pack_pq_codes(codes_u8[:n_keep], k_centroids)
            arrs = {"codebooks": cb_fp16, "codes": pk}
            sm: dict[str, Any] = {
                "dim": d,
                "m_sub": m_s,
                "k": int(k_centroids),
                "n": int(n_keep),
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            if pool_meta is not None:
                sm["pool_meta"] = pool_meta[s_idx]
            scale_metas.append(sm)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])
        header = {"v": 1, "kind": "coreset_pq", "sw": list(scale_weights), "scales": scale_metas}
        return _serialize_s8_container(MAGIC_CORESET_PQ, header, ordered_arrs), header

    payload, header = _pack_fitted(counts)
    while len(payload) > budget_bytes and any(c > 0 for c in counts):
        idx = int(np.argmax(counts))
        counts[idx] -= 1
        payload, header = _pack_fitted(counts)

    return {
        "payload": payload,
        "header": header,
        "raw_bytes": len(payload),
        "slack_bytes": int(budget_bytes) - len(payload),
        "feasible": len(payload) <= budget_bytes and all(c > 0 for c in counts),
        "counts_per_scale": counts,
        "m_sub_per_scale": m_list,
        "k_centroids": int(k_centroids),
        "payload_sha256": sha256(payload).hexdigest(),
    }


def load_coreset_pq_bank(payload: bytes, device: torch.device) -> dict[str, Any]:
    """Deserialize S8PQ container into GPU/CPU codebooks (FP32) + unpacked codes (int64)."""
    t0 = perf_counter()
    header, scales_arrays = _deserialize_s8_container(payload, MAGIC_CORESET_PQ)
    heads: list[dict[str, Any]] = []
    vram_bytes = 0
    for sm, arrs in zip(header["scales"], scales_arrays, strict=True):
        m_sub = int(sm["m_sub"])
        k_c = int(sm["k"])
        cb = torch.as_tensor(arrs["codebooks"], device=device, dtype=torch.float32)  # (M, K, d_sub)
        cb_n2 = (cb * cb).sum(dim=2)  # (M, K)
        codes_u8 = unpack_pq_codes(arrs["codes"], m_sub, k_c)  # (N, M)
        codes_t = torch.as_tensor(codes_u8, device=device, dtype=torch.long)
        vram_bytes += int(
            cb.nelement() * cb.element_size()
            + cb_n2.nelement() * cb_n2.element_size()
            + codes_t.nelement() * codes_t.element_size()
        )
        heads.append({
            "codebooks": cb,
            "codebooks_n2": cb_n2,
            "codes": codes_t,
            "dim": int(sm["dim"]),
            "m_sub": m_sub,
            "k": k_c,
            "n": int(sm["n"]),
        })
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_ms = (perf_counter() - t0) * 1000.0
    return {"header": header, "heads": heads, "load_ms": load_ms, "vram_bytes": vram_bytes}


def decode_pq_bank_vectors(head: dict[str, Any]) -> torch.Tensor:
    """Explicitly reconstruct (N, D) PQ centroid vectors (used for unit-test ADC verification)."""
    cb = head["codebooks"]  # (M, K, d_sub)
    codes = head["codes"]  # (N, M)
    n, m_sub = codes.shape
    d_sub = cb.shape[2]
    if n == 0:
        return torch.zeros((0, m_sub * d_sub), device=cb.device, dtype=torch.float32)
    m_idx = torch.arange(m_sub, device=cb.device, dtype=torch.long)[None, :]
    recon = cb[m_idx, codes]  # (N, M, d_sub)
    return recon.reshape(n, m_sub * d_sub)


@torch.no_grad()
def _score_single_scale_pq_adc(
    tokens: torch.Tensor,
    head: dict[str, Any],
    device: torch.device,
    *,
    query_chunk: int = 2048,
    bank_chunk: int = 2048,
) -> torch.Tensor:
    """Exact Asymmetric Distance Computation (ADC) 1-NN Euclidean distance map (N, H_p, W_p)."""
    n_imgs, n_patches, dim = tokens.shape
    side_p = int(round(math.sqrt(n_patches)))
    if side_p * side_p != n_patches:
        raise ValueError(f"Non-square patch grid: {n_patches}")

    cb = head["codebooks"]       # (M, K, d_sub)
    cb_n2 = head["codebooks_n2"] # (M, K)
    codes = head["codes"]        # (N_bank, M)
    m_sub = head["m_sub"]
    k_c = head["k"]
    d_sub = dim // m_sub
    n_bank = int(codes.shape[0])

    flat = tokens.reshape(-1, dim)
    n_q = int(flat.shape[0])
    if n_bank == 0:
        return torch.zeros((n_imgs, side_p, side_p), device=device, dtype=torch.float32)

    # Pre-shift codes by m * K so LUT lookup is a single flattened index_select / gather
    m_offsets = (torch.arange(m_sub, device=device, dtype=torch.long) * k_c)[None, :]
    flat_codes = codes + m_offsets  # (N_bank, M) in [0, M*K - 1]

    out = torch.empty((n_q,), device=device, dtype=torch.float32)
    for qs in range(0, n_q, query_chunk):
        qe = min(qs + query_chunk, n_q)
        bq = qe - qs
        q = flat[qs:qe].to(device=device, dtype=torch.float32).reshape(bq, m_sub, d_sub)
        # LUT: (M, bq, K) -> permute to (bq, M*K)
        q_m = q.permute(1, 0, 2).contiguous()  # (M, bq, d_sub)
        q_n2 = (q_m * q_m).sum(dim=2, keepdim=True)  # (M, bq, 1)
        lut = (q_n2 + cb_n2.unsqueeze(1) - 2.0 * torch.bmm(q_m, cb.transpose(1, 2))).clamp_min(0.0)
        lut_flat = lut.permute(1, 0, 2).reshape(bq, m_sub * k_c).contiguous()  # (bq, M*K)

        min_d2 = torch.full((bq,), float("inf"), device=device, dtype=torch.float32)
        for bs in range(0, n_bank, bank_chunk):
            be = min(bs + bank_chunk, n_bank)
            fc = flat_codes[bs:be]  # (nb, M)
            # Gather (bq, nb, M) and sum over M -> (bq, nb)
            # Loop over M avoids allocating (bq, nb, M) 3D tensor (keeps peak VRAM tiny!)
            d2 = torch.zeros((bq, be - bs), device=device, dtype=torch.float32)
            for m_i in range(m_sub):
                d2 += lut_flat[:, fc[:, m_i]]
            min_d2 = torch.minimum(min_d2, d2.amin(dim=1))
        out[qs:qe] = torch.sqrt(min_d2.clamp_min(0.0))
    return out.reshape(n_imgs, side_p, side_p)


@torch.no_grad()
def score_coreset_pq_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict[str, Any],
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    query_chunk: int = 2048,
    bank_chunk: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    weights = loaded_bank["header"].get("sw", [0.4, 0.6] if len(heads) == 2 else [1.0 / len(heads)] * len(heads))
    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        raw_map = _score_single_scale_pq_adc(tok, head, device, query_chunk=query_chunk, bank_chunk=bank_chunk)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    scores = mtop1p_score(fused, frac=0.01)
    return scores, fused


# ---------------------------------------------------------------------------
# Random Projection PCA (Ding & Kolaczyk 2013 compressed-data baseline)
# ---------------------------------------------------------------------------


def _rp_orthogonal_matrix(dim: int, d_rp: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic orthonormal projection matrix P of shape (dim, d_rp) generated from seed."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g = torch.randn((dim, d_rp), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1.0
    q = q * signs[None, :]
    return q.to(device=device, dtype=torch.float32)


def encode_rp_pca_bank(
    build_tokens_per_scale: list[torch.Tensor],
    *,
    budget_bytes: int,
    device: torch.device,
    ev_threshold: float = 0.99,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    seed: int = 20308,
) -> dict[str, Any]:
    """Compress DATA via deterministic random projection P (0 stored bytes for P), then store FP16 PCA in R^{d_rp}.

    Maximizes `d_rp <= D` such that the serialized container (`mu` FP16 in R^{d_rp} + adaptive
    FP16 basis in R^{d_rp x r}) fits strictly within `budget_bytes`.
    """
    n_scales = len(build_tokens_per_scale)
    dims = [int(_flatten_tokens(t).shape[1]) for t in build_tokens_per_scale]
    per_scale_target = (budget_bytes - 300) // n_scales
    # In R^{d_rp}, worst-case adaptive FP16 basis + mean takes <= 2 * d_rp * (1 + d_rp // 2) bytes.
    # Choose initial d_rp by solving d_rp^2 + 2 d_rp <= per_scale_target (generous upper bound, then refine).
    d_rps = [min(d, max(16, int(math.floor(math.sqrt(max(16, per_scale_target)))))) for d in dims]

    def _fit_and_pack(cur_drps: list[int]) -> tuple[bytes, dict[str, Any]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        for s_idx, (tok, d_rp) in enumerate(zip(build_tokens_per_scale, cur_drps, strict=True)):
            flat = _flatten_tokens(tok)
            dim = int(flat.shape[1])
            rp_seed = seed + 997 * s_idx
            p_mat = _rp_orthogonal_matrix(dim, d_rp, rp_seed, device)
            # Project in chunks
            n_tot = int(flat.shape[0])
            proj_chunks = []
            for st in range(0, n_tot, 16384):
                proj_chunks.append((flat[st : st + 16384].to(device=device, dtype=torch.float32) @ p_mat).cpu())
            proj_all = torch.cat(proj_chunks, dim=0)
            sp = fit_pca_spectrum(proj_all, device=device, ev_threshold=ev_threshold)
            side = sp.adaptive_side
            m_cols = sp.k_top if side == "top" else sp.k_minor
            u_sel = sp.evecs[:, :m_cols] if side == "top" else sp.evecs[:, d_rp - m_cols :]
            arrs = {
                "mu": np.ascontiguousarray(sp.mu.numpy().astype(np.float16)),
                "basis": np.ascontiguousarray(u_sel.numpy().astype(np.float16)),
            }
            sm = {
                "dim": dim,
                "d_rp": int(d_rp),
                "rp_seed": int(rp_seed),
                "side": side,
                "m": int(m_cols),
                "k_top": int(sp.k_top),
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            scale_metas.append(sm)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])
        header = {"v": 1, "kind": "rp_pca_fp16", "sw": list(scale_weights), "scales": scale_metas}
        return _serialize_s8_container(MAGIC_RP_PCA, header, ordered_arrs), header

    # Grow d_rp while strictly under budget (since adaptive rank <= d_rp / 2, actual bytes can be smaller)
    payload, header = _fit_and_pack(d_rps)
    while len(payload) > budget_bytes and any(dr > 16 for dr in d_rps):
        d_rps = [max(16, dr - 8) for dr in d_rps]
        payload, header = _fit_and_pack(d_rps)

    # Try stepping up gently to use budget efficiently
    for step in (32, 16, 8):
        cand_drps = [min(d, dr + step) for d, dr in zip(dims, d_rps, strict=True)]
        if cand_drps != d_rps:
            cand_payload, cand_header = _fit_and_pack(cand_drps)
            if len(cand_payload) <= budget_bytes:
                d_rps, payload, header = cand_drps, cand_payload, cand_header

    return {
        "payload": payload,
        "header": header,
        "raw_bytes": len(payload),
        "slack_bytes": int(budget_bytes) - len(payload),
        "feasible": len(payload) <= budget_bytes,
        "d_rp_per_scale": d_rps,
        "payload_sha256": sha256(payload).hexdigest(),
    }


def load_rp_pca_bank(payload: bytes, device: torch.device) -> dict[str, Any]:
    t0 = perf_counter()
    header, scales_arrays = _deserialize_s8_container(payload, MAGIC_RP_PCA)
    heads: list[dict[str, Any]] = []
    for sm, arrs in zip(header["scales"], scales_arrays, strict=True):
        p_mat = _rp_orthogonal_matrix(int(sm["dim"]), int(sm["d_rp"]), int(sm["rp_seed"]), device)
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)
        u_hat = torch.as_tensor(arrs["basis"], device=device, dtype=torch.float32)
        if u_hat.shape[1] > 0:
            q_mat, _ = torch.linalg.qr(u_hat, mode="reduced")
        else:
            q_mat = u_hat
        heads.append({
            "P": p_mat,
            "mu": mu,
            "Q": q_mat,
            "side": str(sm["side"]),
            "dim": int(sm["dim"]),
            "d_rp": int(sm["d_rp"]),
            "m": int(sm["m"]),
        })
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"header": header, "heads": heads, "load_ms": (perf_counter() - t0) * 1000.0}


@torch.no_grad()
def score_rp_pca_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict[str, Any],
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    weights = loaded_bank["header"].get("sw", [0.4, 0.6] if len(heads) == 2 else [1.0 / len(heads)] * len(heads))
    fused = None
    for tok, head, w in zip(tokens_per_scale, heads, weights, strict=True):
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        p_mat = head["P"]
        mu = head["mu"]
        q_mat = head["Q"]
        side = head["side"]
        m = head["m"]
        chunks = []
        for st in range(0, n_imgs, batch_size):
            x = tok[st : st + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z = (x @ p_mat) - mu
            if side == "top":
                if m == 0:
                    err = z.square().sum(dim=-1)
                else:
                    proj = z @ q_mat
                    err = (z - proj @ q_mat.T).square().sum(dim=-1)
            else:
                err = torch.zeros(z.shape[0], device=device, dtype=torch.float32) if m == 0 else (z @ q_mat).square().sum(dim=-1)
            chunks.append(err.reshape(-1, side_p, side_p))
        raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    return mtop1p_score(fused, frac=0.01), fused


# ---------------------------------------------------------------------------
# Single-Scale & Two-Scale FP16 Subspace Helpers (delegating to locked SC3B)
# ---------------------------------------------------------------------------


def encode_and_score_single_scale_subspace(
    spectrum: PCASpectrum,
    test_tokens: torch.Tensor,
    *,
    side_mode: str,
    codec: str,
    budget_bytes: int | None,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    cfg = SubspaceCodecConfig(
        side_mode=side_mode,
        codec=codec,
        budget_bytes=budget_bytes,
        allocation_mode="equal",
        scale_weights=(1.0,),
    )
    enc = encode_class_bank([spectrum], cfg)
    loaded = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
    scores, maps = score_multiscale_bank([test_tokens], loaded, device)
    return enc, scores, maps


def encode_and_score_twoscale_fp16_subspace(
    spectra: list[PCASpectrum],
    test_tokens_per_scale: list[torch.Tensor],
    *,
    side_mode: str,
    budget_bytes: int | None,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    cfg = SubspaceCodecConfig(
        side_mode=side_mode,
        codec="fp16",
        budget_bytes=budget_bytes,
        allocation_mode="equal",
        scale_weights=(0.4, 0.6),
    )
    enc = encode_class_bank(spectra, cfg)
    loaded = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
    scores, maps = score_multiscale_bank(test_tokens_per_scale, loaded, device)
    return enc, scores, maps


# ---------------------------------------------------------------------------
# Ledoit-Wolf Shrinkage & Floor / Ceiling Baselines (A1 Mean-only, A2 Diag-LW,
# A3 Full Cholesky-FP16 Mahalanobis, A4 Post-QR Diagonal-LW Weighted Minor)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_ledoit_wolf_cov_f64(
    tokens: torch.Tensor,
    *,
    device: torch.device,
    chunk_size: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact streaming Ledoit-Wolf (2004) linear shrinkage covariance in float64.

    Computes sample covariance S = (1/N) sum z_t z_t^T and optimal shrinkage
    intensity alpha* toward mu_bar * I using the exact Ledoit-Wolf formula:
        delta^2 = ||S - mu_bar I||_F^2
        beta^2  = (1 / N^2) sum_t ||z_t z_t^T - S||_F^2
                = (1 / N^2) (sum_t ||z_t||_2^4 - N ||S||_F^2)
        alpha*  = clamp(beta^2 / delta^2, 0, 1)
        Sigma_LW = (1 - alpha*) S + alpha* mu_bar I
    Returns (mu_f64 (D,), sigma_lw_f64 (D, D), alpha_lw).
    """
    flat = _flatten_tokens(tokens)
    n_tok, dim = int(flat.shape[0]), int(flat.shape[1])
    if n_tok < 2:
        raise ValueError("Ledoit-Wolf requires at least 2 tokens")

    mu = torch.zeros(dim, device=device, dtype=torch.float64)
    for st in range(0, n_tok, chunk_size):
        mu += flat[st : st + chunk_size].to(device=device, dtype=torch.float64).sum(dim=0)
    mu /= float(n_tok)

    s_mat = torch.zeros((dim, dim), device=device, dtype=torch.float64)
    sum_norm4 = 0.0
    for st in range(0, n_tok, chunk_size):
        z = flat[st : st + chunk_size].to(device=device, dtype=torch.float64) - mu
        s_mat += z.T @ z
        z_n2 = (z * z).sum(dim=1)
        sum_norm4 += float((z_n2 * z_n2).sum().item())
    s_mat = 0.5 * (s_mat + s_mat.T) / float(n_tok)

    mu_bar = float(torch.trace(s_mat).item()) / float(dim)
    s_frob_sq = float((s_mat * s_mat).sum().item())
    # ||S - mu_bar I||_F^2 = ||S||_F^2 - 2 mu_bar tr(S) + D mu_bar^2 = ||S||_F^2 - D mu_bar^2
    delta_sq = max(s_frob_sq - float(dim) * mu_bar * mu_bar, 0.0)
    # Exact identity: sum_t ||z_t z_t^T - S||_F^2 = sum_t ||z_t||_2^4 - N ||S||_F^2
    beta_sq = max((sum_norm4 - float(n_tok) * s_frob_sq) / (float(n_tok) * float(n_tok)), 0.0)
    alpha = 1.0 if delta_sq <= 1e-18 else float(min(1.0, max(0.0, beta_sq / delta_sq)))

    sigma_lw = (1.0 - alpha) * s_mat
    sigma_lw.diagonal().add_(alpha * mu_bar)
    sigma_lw = 0.5 * (sigma_lw + sigma_lw.T)
    return mu.cpu(), sigma_lw.cpu(), alpha


def encode_mean_only_bank(
    spectra: list[PCASpectrum],
    *,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
) -> dict[str, Any]:
    """A1 Floor: store only FP16 mean vector mu per scale (~3 KiB total), score ||x - mu||_2^2."""
    scale_metas = []
    ordered_arrs = []
    for sp in spectra:
        mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
        scale_metas.append({
            "dim": sp.dim,
            "arrays": {"mu": {"dtype": str(mu_fp16.dtype), "shape": list(mu_fp16.shape), "nbytes": int(mu_fp16.nbytes)}},
        })
        ordered_arrs.append(mu_fp16)
    header = {"v": 1, "kind": "mean_only", "sw": list(scale_weights), "scales": scale_metas}
    payload = _serialize_s8_container(MAGIC_MEAN_ONLY, header, ordered_arrs)
    return {"payload": payload, "header": header, "raw_bytes": len(payload), "feasible": True, "payload_sha256": sha256(payload).hexdigest()}


@torch.no_grad()
def score_mean_only_bank(
    tokens_per_scale: list[torch.Tensor],
    payload: bytes,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    header, scales_arrs = _deserialize_s8_container(payload, MAGIC_MEAN_ONLY)
    weights = header.get("sw", [0.4, 0.6])
    fused = None
    for tok, arrs, w in zip(tokens_per_scale, scales_arrs, weights, strict=True):
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        chunks = []
        for st in range(0, n_imgs, batch_size):
            x = tok[st : st + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            err = (x - mu).square().sum(dim=-1)
            chunks.append(err.reshape(-1, side_p, side_p))
        raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    return mtop1p_score(fused, frac=0.01), fused


def encode_diag_lw_bank(
    mus_f64: list[torch.Tensor],
    sigmas_lw_f64: list[torch.Tensor],
    *,
    var_floor: float = 1e-5,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
) -> dict[str, Any]:
    """A2 Floor: store FP16 mean + diagonal of Ledoit-Wolf covariance (~6 KiB total)."""
    scale_metas = []
    ordered_arrs = []
    for mu, sig in zip(mus_f64, sigmas_lw_f64, strict=True):
        mu_fp16 = np.ascontiguousarray(mu.float().numpy().astype(np.float16))
        diag_v = torch.diagonal(sig).clamp_min(var_floor).float().numpy().astype(np.float16)
        arrs = {"mu": mu_fp16, "var_diag": np.ascontiguousarray(diag_v)}
        scale_metas.append({
            "dim": int(mu.numel()),
            "var_floor": float(var_floor),
            "arrays": {k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)} for k, a in arrs.items()},
        })
        for k in sorted(arrs.keys()):
            ordered_arrs.append(arrs[k])
    header = {"v": 1, "kind": "diag_lw_gaussian", "sw": list(scale_weights), "scales": scale_metas}
    payload = _serialize_s8_container(MAGIC_DIAG_LW, header, ordered_arrs)
    return {"payload": payload, "header": header, "raw_bytes": len(payload), "feasible": True, "payload_sha256": sha256(payload).hexdigest()}


@torch.no_grad()
def score_diag_lw_bank(
    tokens_per_scale: list[torch.Tensor],
    payload: bytes,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    header, scales_arrs = _deserialize_s8_container(payload, MAGIC_DIAG_LW)
    weights = header.get("sw", [0.4, 0.6])
    fused = None
    for tok, sm, arrs, w in zip(tokens_per_scale, header["scales"], scales_arrs, weights, strict=True):
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)
        v_floor = float(sm.get("var_floor", 1e-5))
        inv_var = 1.0 / torch.as_tensor(arrs["var_diag"], device=device, dtype=torch.float32).clamp_min(v_floor)
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        chunks = []
        for st in range(0, n_imgs, batch_size):
            x = tok[st : st + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            err = ((x - mu).square() * inv_var[None, :]).sum(dim=-1)
            chunks.append(err.reshape(-1, side_p, side_p))
        raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    return mtop1p_score(fused, frac=0.01), fused


def encode_full_mahalanobis_lw_bank(
    mus_f64: list[torch.Tensor],
    sigmas_lw_f64: list[torch.Tensor],
    *,
    diag_jitter: float = 1e-5,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
) -> dict[str, Any]:
    """A3 High-Byte Reference: Full Ledoit-Wolf Mahalanobis stored via packed lower-triangular Cholesky L in FP16.

    Storing Cholesky factor L (Sigma_LW = L L^T) instead of raw Sigma^{-1} guarantees strict
    non-negative quadratic scores ||L^{-1} z||_2^2 after FP16 round-trip (~1,156.5 KiB for 2 scales).
    """
    scale_metas = []
    ordered_arrs = []
    for mu, sig in zip(mus_f64, sigmas_lw_f64, strict=True):
        dim = int(mu.numel())
        s_sym = 0.5 * (sig.to(dtype=torch.float64) + sig.to(dtype=torch.float64).T)
        jitter = diag_jitter * max(float(torch.trace(s_sym).item()) / float(dim), 1.0)
        s_pd = s_sym + jitter * torch.eye(dim, dtype=torch.float64)
        l_mat = torch.linalg.cholesky(s_pd)  # lower triangular (D, D)
        tril_idx = torch.tril_indices(dim, dim)
        l_packed = l_mat[tril_idx[0], tril_idx[1]].float().numpy().astype(np.float16)
        # Ensure diagonal entries stay strictly positive after FP16 rounding
        l_rec = np.zeros((dim, dim), dtype=np.float32)
        l_rec[tril_idx[0].numpy(), tril_idx[1].numpy()] = l_packed.astype(np.float32)
        diag_min = float(np.min(np.diag(l_rec)))
        if diag_min <= 1e-5:
            np.fill_diagonal(l_rec, np.maximum(np.diag(l_rec), 1e-4))
            l_packed = l_rec[tril_idx[0].numpy(), tril_idx[1].numpy()].astype(np.float16)
        mu_fp16 = np.ascontiguousarray(mu.float().numpy().astype(np.float16))
        arrs = {"mu": mu_fp16, "chol_tril": np.ascontiguousarray(l_packed)}
        scale_metas.append({
            "dim": dim,
            "arrays": {k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)} for k, a in arrs.items()},
        })
        for k in sorted(arrs.keys()):
            ordered_arrs.append(arrs[k])
    header = {"v": 1, "kind": "full_mahalanobis_lw_chol_fp16", "sw": list(scale_weights), "scales": scale_metas}
    payload = _serialize_s8_container(MAGIC_MAHAL_LW, header, ordered_arrs)
    return {"payload": payload, "header": header, "raw_bytes": len(payload), "feasible": True, "payload_sha256": sha256(payload).hexdigest()}


@torch.no_grad()
def score_full_mahalanobis_lw_bank(
    tokens_per_scale: list[torch.Tensor],
    payload: bytes,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    header, scales_arrs = _deserialize_s8_container(payload, MAGIC_MAHAL_LW)
    weights = header.get("sw", [0.4, 0.6])
    fused = None
    for tok, sm, arrs, w in zip(tokens_per_scale, header["scales"], scales_arrs, weights, strict=True):
        dim = int(sm["dim"])
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)
        tril_idx = torch.tril_indices(dim, dim, device=device)
        l_mat = torch.zeros((dim, dim), device=device, dtype=torch.float32)
        l_mat[tril_idx[0], tril_idx[1]] = torch.as_tensor(arrs["chol_tril"], device=device, dtype=torch.float32)
        l_mat.diagonal().clamp_min_(1e-5)

        n_imgs, n_patches, _ = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        chunks = []
        for st in range(0, n_imgs, batch_size):
            x = tok[st : st + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z_t = (x - mu).T  # (D, B)
            sol = torch.linalg.solve_triangular(l_mat, z_t, upper=False)  # (D, B)
            err = sol.square().sum(dim=0)  # (B,)
            chunks.append(err.reshape(-1, side_p, side_p))
        raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)
    return mtop1p_score(fused, frac=0.01), fused


def encode_and_score_weighted_minor_lw(
    sc3b_payload: bytes,
    sigmas_lw_f64: list[torch.Tensor],
    test_tokens_per_scale: list[torch.Tensor],
    device: torch.device,
    *,
    budget_bytes: int | None = None,
    var_floor: float = 1e-5,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """A4: Post-QR diagonal Ledoit-Wolf weighted minor subspace (weights v_j = q_j^T Sigma_LW q_j).

    Accounts explicitly for +2*m bytes of FP16 inverse-variance weights on top of `sc3b_payload`.
    """
    loaded = load_class_bank(sc3b_payload, device, compute_diagnostics=False)
    heads = loaded["heads"]
    weights = loaded["header"].get("sw", [0.4, 0.6])
    extra_weight_bytes = 0
    fused = None
    for tok, head, sig, w in zip(test_tokens_per_scale, heads, sigmas_lw_f64, weights, strict=True):
        q_mat = head["Q"]  # (D, m) FP32 on device
        mu = head["mu"]
        m = int(q_mat.shape[1])
        extra_weight_bytes += 2 * m
        n_imgs, n_patches, dim = tok.shape
        side_p = int(round(math.sqrt(n_patches)))
        if m == 0:
            raw_map = torch.zeros((n_imgs, side_p, side_p), device=device, dtype=torch.float32)
        else:
            q64 = q_mat.to(device=torch.device("cpu"), dtype=torch.float64)
            v_diag = (q64 * (sig.to(dtype=torch.float64) @ q64)).sum(dim=0).clamp_min(var_floor)
            inv_v_fp16 = (1.0 / v_diag).float().clamp(max=65000.0).to(torch.float16)
            inv_v = inv_v_fp16.to(device=device, dtype=torch.float32)
            chunks = []
            for st in range(0, n_imgs, 32):
                x = tok[st : st + 32].to(device=device, dtype=torch.float32).reshape(-1, dim)
                proj = (x - mu) @ q_mat
                err = (proj.square() * inv_v[None, :]).sum(dim=-1)
                chunks.append(err.reshape(-1, side_p, side_p))
            raw_map = torch.cat(chunks, dim=0)
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (w * up) if fused is None else (fused + w * up)

    total_bytes = len(sc3b_payload) + extra_weight_bytes
    meta = {
        "raw_bytes": total_bytes,
        "slack_bytes": (int(budget_bytes) - total_bytes) if budget_bytes is not None else 0,
        "feasible": (total_bytes <= budget_bytes) if budget_bytes is not None else True,
        "extra_weight_bytes": extra_weight_bytes,
    }
    return meta, mtop1p_score(fused, frac=0.01), fused
