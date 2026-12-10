"""Stage 8 — SC203 baseline package GPU runner (strictly additive, Dev-27, NVIDIA L4).

Adds the missing baselines on the SAME frozen DINOv2 features, SAME locked Dev-27 splits, SAME
post-processing (bilinear 224, Gaussian blur k=3 sigma=4, fusion 0.4*M392 + 0.6*M784, mtop1p) and
SAME metrics as Stages 1-7, so every arm is directly comparable with the published SC203 numbers.

Arms (method ids match sc203_bplus/baselines/tier0_tables_figs.py):
  A1 mean_only        ||x - mu||^2                                   fixed  (mu fp16)
  A2 diag_gauss       sum (x-mu)^2 / (var + 1e-3*mean(var))          fixed  (mu, var fp16)
  A3 maha_lw          z^T P z, P = inv(Ledoit-Wolf covariance)       fixed  (upper-tri fp16)
  A4 lw_minor         S2 minor columns + weights 1/(lambda+mean_minor_lambda), cap incl. weights
  A5 top_S2           top side + left-DCT + INT4 + S2 GPTQ (fair top competitor)
     top_fp32_matched top side FP32 at the same column count as top_S2 (oracle, bytes not capped)
  A6 coreset1pct_knn  PatchCore-style 1% greedy k-center coreset (JL d=128) + exact 1-NN distance
     rand10pct_knn    random 10% subsample + exact 1-NN distance
  A7 kmeans_knn       k-means centroids (INT8, per-centroid fp16 scale) + 1-NN distance, byte-capped
  A8 S2_784only / S2_392only  single-scale S2 bank with the whole budget on one scale
  A9 (--arch s14)     s14_S2_gptq4, s14_Bplus_int8, s14_C0_dct4 on DINOv2-S/14
  A0+ S2/C0/B+ at 16k/32k (new budgets) + lossless sizes (zlib-6 / zstd-19 / LZMA-9e) of serialized banks

Byte rule: every capped arm counts ALL stored bytes of its own serialized container (raw, uncompressed).
Leakage rule: every statistic (mu, covariance, PCA, coreset, k-means) is fit on build-normal tokens only.

Usage (Colab, after cell 9 unpacks the bundle):
  python -m sc203_bplus.runners.stage8_baselines --arch b14 --drive-out /content/drive/MyDrive/SC203_FINAL_MODEL
  python -m sc203_bplus.runners.stage8_baselines --arch s14 ...
  python -m sc203_bplus.runners.stage8_baselines --smoke          # CPU synthetic end-to-end check
"""

from __future__ import annotations

import argparse
import csv
import gc
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Callable
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import DATASET_SOURCES, expected_mask_geometry, load_locked_manifest_split
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    bytes_per_column,
    dequantize_int8_columns,
    encode_class_bank,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    quantize_int8_columns,
    score_multiscale_bank,
    score_single_scale_tokens,
    serialize_class_bank,
)
from sc203_bplus.runners.stage7_v3_optim import (
    _encode_int4_left_variant,
    aggregate_dev27_bootstrap,
    compute_build_cov_f64,
    compute_category_bootstrap_vectors,
    encode_stage7_bank,
    get_runtime_fingerprint,
    load_category_boot_npz,
    save_category_boot_npz,
)

try:  # optional on Colab (pip install zstandard); lossless column left empty otherwise
    import zstandard as _zstd
except ImportError:  # pragma: no cover
    _zstd = None

PROTOCOL = "sc203-stage8-baselines-v1-2026-12"
ROOT_SEED = 20308
OUT_SUBDIR = "11_baseline_package_v1"
FUSION_WEIGHTS = (0.4, 0.6)
KIB = 1024
DIAG_VAR_FLOOR_REL = 1e-3          # fixed, not tuned: variance floor relative to mean variance
CORESET_FRAC = 0.01
RAND_FRAC = 0.10
JL_DIM = 128
KMEANS_ITERS = 25
KMEANS_MAX_FIT_TOKENS = 200_000
KMEANS_SEEDS_AT_64K = (0, 1, 2)

B14_BUDGETS = {
    "S2_gptq4": ("32k", "16k", "64k", "full"),       # 64k/full re-encoded only to pair maps for bootstrap
    "C0_dct4": ("32k", "16k"),
    "Bplus_int8": ("32k", "16k"),
    "top_S2": ("full", "256k", "128k", "64k", "32k", "16k"),
    "lw_minor": ("full", "64k"),
    "kmeans_knn": ("256k", "128k", "64k", "32k", "16k"),
    "S2_784only": ("full", "128k", "64k", "32k"),
    "S2_392only": ("full", "128k", "64k", "32k"),
}
LOSSLESS_SPECS = (("top_fp16", "full"), ("Bplus_int8", "full"), ("Bplus_int8", "128k"), ("Bplus_int8", "64k"),
                  ("C0_dct4", "full"), ("C0_dct4", "128k"), ("C0_dct4", "64k"),
                  ("S2_gptq4", "full"), ("S2_gptq4", "128k"), ("S2_gptq4", "64k"))
S14_BUDGETS = {"s14_S2_gptq4": ("full", "64k", "32k", "16k"), "s14_Bplus_int8": ("full", "64k"), "s14_C0_dct4": ("64k",)}

# Contrasts paired on identical test images (tags = f"{method}_{budget}")
B14_CONTRASTS = [
    ("S2_gptq4_64k", "top_S2_64k"), ("S2_gptq4_64k", "kmeans_knn_64k"), ("S2_gptq4_64k", "lw_minor_64k"),
    ("S2_gptq4_64k", "S2_784only_64k"), ("S2_gptq4_64k", "top_fp16_full"), ("S2_gptq4_64k", "mean_only_fixed"),
    ("S2_gptq4_64k", "diag_gauss_fixed"), ("S2_gptq4_full", "maha_lw_fixed"), ("S2_gptq4_full", "coreset1pct_knn_fixed"),
    ("S2_gptq4_full", "top_S2_full"), ("top_S2_64k", "top_fp16_full"), ("kmeans_knn_64k", "top_fp16_full"),
]


SUPPORTED_TIERS = ("L4", "T4")
B14_ARMS: tuple[str, ...] = (
    "S2_gptq4",
    "C0_dct4",
    "Bplus_int8",
    "mean_only",
    "diag_gauss",
    "maha_lw",
    "lw_minor",
    "top_S2",
    "top_fp32_matched",
    "coreset1pct_knn",
    "rand10pct_knn",
    "kmeans_knn",
    "S2_784only",
    "S2_392only",
)
S14_ARMS: tuple[str, ...] = tuple(S14_BUDGETS.keys())
VALID_ARMS: dict[str, tuple[str, ...]] = {"b14": B14_ARMS, "s14": S14_ARMS}
REFERENCE_TAGS: frozenset[str] = frozenset({"top_fp16_full", "S2_gptq4_64k", "S2_gptq4_full"})


def stage8_out_dirname(gpu_tier: str, label: str | None = None) -> str:
    """L4 -> stage8_baselines (canonical); T4 -> stage8_baselines_t4; other -> stage8_baselines_<label|other>."""
    if gpu_tier == "L4":
        return "stage8_baselines"
    if gpu_tier == "T4":
        return "stage8_baselines_t4"
    safe = re.sub(r"[^a-z0-9_]+", "", (label or "").lower()) or "other"
    return f"stage8_baselines_{safe}"


def parse_arms(arms: list[str] | tuple[str, ...] | set[str] | None, arch: str = "b14") -> set[str] | None:
    """Validate optional arm subset for arch; raises ValueError listing valid ids on unknown entries."""
    if arms is None:
        return None
    if arch not in VALID_ARMS:
        raise ValueError(f"Unknown arch: {arch!r} (expected one of {', '.join(VALID_ARMS)})")
    valid = VALID_ARMS[arch]
    parsed: list[str] = []
    for item in arms:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                parsed.append(part)
    if not parsed:
        raise ValueError(f"--arms requires at least one arm id for arch={arch}. Valid ids: {', '.join(valid)}")
    bad = sorted(set(parsed) - set(valid))
    if bad:
        raise ValueError(f"Invalid arm id(s) for arch={arch}: {', '.join(bad)}. Valid ids: {', '.join(valid)}")
    return set(parsed)


def filter_contrasts(contrasts: list[dict[str, str]], arms: set[str] | None) -> list[dict[str, str]]:
    """Keep only contrasts whose endpoints are reference tags or in the selected arms."""
    if arms is None:
        return list(contrasts)

    def _available(tag: str) -> bool:
        return tag in REFERENCE_TAGS or tag.rsplit("_", 1)[0] in arms

    return [c for c in contrasts if _available(c["tag_a"]) and _available(c["tag_b"])]


def budget_bytes(label: str) -> int | None:
    return None if label in ("full", "fixed") else int(label.rstrip("k")) * KIB


def contrasts_from_pairs(pairs: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": f"S8_{a}_vs_{b}", "tag_a": a, "tag_b": b, "family": "stage8_baseline", "budget": a.rsplit("_", 1)[1]}
            for a, b in pairs]


# ---------------------------------------------------------------------------
# Byte accounting
# ---------------------------------------------------------------------------

def pack_container(arm: str, arrays: dict[str, np.ndarray], meta: dict[str, Any] | None = None) -> bytes:
    """Serialize any baseline bank with the same MAGIC + JSON header + raw arrays layout as SC3B."""
    names = sorted(arrays)
    header = {
        "v": 1,
        "arm": arm,
        "scales": [],
        "meta": meta or {},
        "extra_arrays": {n: {"dtype": str(arrays[n].dtype), "shape": list(arrays[n].shape), "nbytes": int(arrays[n].nbytes)} for n in names},
    }
    return serialize_class_bank(header, [np.ascontiguousarray(arrays[n]) for n in names])


def lossless_sizes(payload: bytes) -> dict[str, float]:
    out = {"zip_kib": len(zlib.compress(payload, level=6)) / KIB,
           "lzma_kib": len(lzma.compress(payload, preset=9 | lzma.PRESET_EXTREME)) / KIB,
           "zstd_kib": float("nan")}
    if _zstd is not None:
        out["zstd_kib"] = len(_zstd.ZstdCompressor(level=19).compress(payload)) / KIB
    return out


# ---------------------------------------------------------------------------
# Scoring helpers (identical post-processing to score_multiscale_bank)
# ---------------------------------------------------------------------------

def fuse_raw_maps(raw_maps: list[torch.Tensor], weights: tuple[float, ...], *, out_size=(224, 224)) -> tuple[torch.Tensor, torch.Tensor]:
    fused = None
    for raw, w in zip(raw_maps, weights, strict=True):
        up = F.interpolate(raw.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        up = gaussian_blur_separable(up, k_size=3, sigma=4.0)
        fused = w * up if fused is None else fused + w * up
    return mtop1p_score(fused, frac=0.01), fused


def score_tokens(tokens: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor], device: torch.device, *, batch: int = 16) -> torch.Tensor:
    n, p, d = tokens.shape
    side = int(round(math.sqrt(p)))
    if side * side != p:
        raise ValueError(f"Non-square patch grid: {p}")
    out = []
    for s in range(0, n, batch):
        x = tokens[s : s + batch].to(device=device, dtype=torch.float32).reshape(-1, d)
        out.append(fn(x).reshape(-1, side, side))
    return torch.cat(out, dim=0)


def flat_tokens(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.reshape(-1, tokens.shape[-1])


# ---------------------------------------------------------------------------
# A1-A3: parametric floors and the Mahalanobis anchor
# ---------------------------------------------------------------------------

def ledoit_wolf_shrinkage(tokens: torch.Tensor, mu: torch.Tensor, cov: torch.Tensor, *, device: torch.device, chunk: int = 16384) -> float:
    """Analytic Ledoit-Wolf (2004) shrinkage toward (tr(S)/D) I, computed from build tokens only."""
    flat = flat_tokens(tokens)
    n, d = int(flat.shape[0]), int(flat.shape[1])
    s = cov.to(device=device, dtype=torch.float64)
    mu_d = mu.to(device=device, dtype=torch.float64)
    m = float(torch.trace(s).item()) / d
    d2 = float(torch.linalg.norm(s - m * torch.eye(d, device=device, dtype=torch.float64)) ** 2)
    s_fro2 = float(torch.linalg.norm(s) ** 2)
    acc = 0.0
    for st in range(0, n, chunk):
        z = flat[st : st + chunk].to(device=device, dtype=torch.float64) - mu_d
        nz = (z * z).sum(-1)
        zsz = ((z @ s) * z).sum(-1)
        acc += float((nz * nz - 2.0 * zsz + s_fro2).sum().item())
    b2 = min(acc / float(n) ** 2, d2)
    return float(b2 / d2) if d2 > 0 else 1.0


def arm_mean_only(mus16: list[torch.Tensor]):
    payload = pack_container("mean_only", {f"mu_{i}": m.numpy() for i, m in enumerate(mus16)})
    fns = [lambda x, m=m: (x - m.to(x.device, torch.float32)).square().sum(-1) for m in mus16]
    return payload, fns


def arm_diag_gauss(mus16: list[torch.Tensor], covs64: list[torch.Tensor]):
    arrays, fns = {}, []
    for i, (m, c) in enumerate(zip(mus16, covs64, strict=True)):
        var = torch.diagonal(c).clamp_min(0.0)
        var = (var + DIAG_VAR_FLOOR_REL * var.mean()).to(torch.float16)
        arrays[f"mu_{i}"], arrays[f"var_{i}"] = m.numpy(), var.numpy()
        fns.append(lambda x, m=m, v=var: ((x - m.to(x.device, torch.float32)).square() / v.to(x.device, torch.float32)).sum(-1))
    return pack_container("diag_gauss", arrays, {"var_floor_rel": DIAG_VAR_FLOOR_REL}), fns


def arm_maha_lw(b_toks, mus64, covs64, mus16, device):
    arrays, fns, rhos = {}, [], []
    for i, (tok, mu, c, m16) in enumerate(zip(b_toks, mus64, covs64, mus16, strict=True)):
        d = c.shape[0]
        rho = ledoit_wolf_shrinkage(tok, mu, c, device=device)
        sig = (1.0 - rho) * c + rho * (float(torch.trace(c)) / d) * torch.eye(d, dtype=torch.float64)
        prec = torch.linalg.inv(sig)
        prec = 0.5 * (prec + prec.T)
        # FP32 upper triangle: FP16 rounding of an ill-conditioned precision matrix can break PSD
        # (audit finding #1). This anchor is uncapped (~2.3 MiB for 2 scales), so precision wins.
        iu = torch.triu_indices(d, d)
        upper32 = prec[iu[0], iu[1]].to(torch.float32)
        arrays[f"mu_{i}"] = m16.numpy()
        arrays[f"prec_upper_{i}"] = upper32.numpy()
        p = torch.zeros((d, d), dtype=torch.float32)
        p[iu[0], iu[1]] = upper32
        p = (p + p.T - torch.diag(torch.diagonal(p))).to(device)
        rhos.append(rho)
        fns.append(lambda x, m=m16, p=p: (((x - m.to(x.device, torch.float32)) @ p.to(x.device)) * (x - m.to(x.device, torch.float32))).sum(-1))
    return pack_container("maha_lw", arrays, {"lw_rho": rhos}), fns, rhos


# ---------------------------------------------------------------------------
# A4/A5/A8: subspace variants built on the locked SC3B container
# ---------------------------------------------------------------------------

def lw_minor_weights(sp: PCASpectrum, m: int) -> np.ndarray:
    """1/(lambda_i + mean minor lambda), rescaled so sum_i w_i*lambda_i == sum_i lambda_i (same normal energy)."""
    lam = sp.evals[sp.dim - m :].numpy().astype(np.float64)
    lam_bar = max(float(sp.evals[sp.k_top :].mean()), 1e-12 * float(sp.evals.max()), 1e-30)
    w = 1.0 / (lam + lam_bar)
    w *= lam.sum() / max(float((w * lam).sum()), 1e-30)
    return w.astype(np.float16)


def encode_lw_minor(spectra, covs64, b_label: str) -> dict[str, Any]:
    """S2 minor bank + per-column weights, all inside the cap.

    Column/weight correspondence: S2 stores only the LEFT DCT (no right C_m), so the decoded basis keeps
    the eigen-order of its columns and load-time QR changes each column by O(quantization error) only;
    the weight of column j is therefore the weight of eigen-direction j (squared projection is sign-invariant).
    """
    cap = budget_bytes(b_label)
    min_bpc = min(bytes_per_column(sp.dim, "int4_dct") for sp in spectra)
    reserve = 0 if cap is None else 2 * (cap // min_bpc + 8) + 256
    enc = encode_stage7_bank(spectra, covs64, "S2", None if cap is None else cap - reserve)
    if any(s != "minor" for s in enc["sides_per_scale"]):
        raise RuntimeError("lw_minor assumes the minor side (true for all locked Dev-27 classes)")
    ws = [lw_minor_weights(sp, m) for sp, m in zip(spectra, enc["cols_per_scale"], strict=True)]
    wpay = pack_container("lw_minor_weights", {f"w_{i}": w for i, w in enumerate(ws)})
    total = len(enc["payload"]) + len(wpay)
    if cap is not None and total > cap:
        raise RuntimeError(f"lw_minor exceeded cap: {total} > {cap}")
    return {"enc": enc, "weights": ws, "raw_bytes": total, "payload_for_lossless": enc["payload"] + wpay}


def encode_single_scale_s2(sp: PCASpectrum, cov64: torch.Tensor, b_label: str) -> dict[str, Any]:
    cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True,
                              budget_bytes=budget_bytes(b_label), scale_weights=(1.0,))
    return _encode_int4_left_variant([sp], [cov64], "S2", cfg)


def encode_top_s2(spectra, covs64, b_label: str) -> dict[str, Any]:
    cfg = SubspaceCodecConfig(side_mode="top", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes(b_label))
    return _encode_int4_left_variant(spectra, covs64, "S2", cfg)


# ---------------------------------------------------------------------------
# A6/A7: memory-bank (kNN) baselines on the same tokens
# ---------------------------------------------------------------------------

def jl_greedy_coreset_indices(feats: torch.Tensor, n_sel: int, *, device: torch.device, seed: int, d_proj: int = JL_DIM, chunk: int = 65536) -> torch.Tensor:
    """PatchCore greedy k-center selection on a Gaussian JL projection (selection only; bank keeps full D)."""
    n, d = int(feats.shape[0]), int(feats.shape[1])
    n_sel = max(1, min(int(n_sel), n))
    g = torch.Generator().manual_seed(int(seed))
    r = (torch.randn(d, d_proj, generator=g) / math.sqrt(d_proj)).to(device)
    proj = torch.cat([feats[s : s + chunk].to(device=device, dtype=torch.float32) @ r for s in range(0, n, chunk)], dim=0)
    p2 = proj.square().sum(-1)
    start = int(torch.randint(0, n, (1,), generator=g).item())
    sel = [start]
    min_d = (p2 + p2[start] - 2.0 * (proj @ proj[start])).clamp_min(0.0)
    min_d[start] = -1.0  # never re-pick a selected token (duplicates would shrink the coreset)
    for _ in range(n_sel - 1):
        idx = int(torch.argmax(min_d).item())
        sel.append(idx)
        min_d = torch.minimum(min_d, (p2 + p2[idx] - 2.0 * (proj @ proj[idx])).clamp_min(0.0))
        min_d[idx] = -1.0  # earlier picks stay at -1 because minimum(-1, d>=0) == -1
    return torch.tensor(sorted(sel), dtype=torch.long)


def kmeans_centroids(
    feats: torch.Tensor,
    k: int,
    *,
    device: torch.device,
    seed: int,
    iters: int = KMEANS_ITERS,
    row_chunk: int = 8192,
    bank_chunk: int = 16384,
) -> torch.Tensor:
    """k-means++ init + Lloyd on a seeded subsample of build tokens (<= KMEANS_MAX_FIT_TOKENS)."""
    n = int(feats.shape[0])
    g = torch.Generator().manual_seed(int(seed))
    take = torch.randperm(n, generator=g)[: min(n, KMEANS_MAX_FIT_TOKENS)]
    x = feats[take].to(device=device, dtype=torch.float32)
    k = max(1, min(int(k), x.shape[0]))
    c = x[int(torch.randint(0, x.shape[0], (1,), generator=g).item())].unsqueeze(0)
    d2 = (x - c[0]).square().sum(-1)
    for _ in range(1, k):
        p = (d2 / d2.sum().clamp_min(1e-30)).cpu().double()
        i = int(torch.multinomial(p, 1, generator=g).item()) if float(p.sum()) > 0 else int(torch.randint(0, x.shape[0], (1,), generator=g).item())
        c = torch.cat([c, x[i : i + 1]], dim=0)
        d2 = torch.minimum(d2, (x - x[i]).square().sum(-1))
    del d2
    for _ in range(iters):
        assign = nn_dist(x, c, return_index=True, row_chunk=row_chunk, bank_chunk=bank_chunk)[1]
        cnt = torch.bincount(assign, minlength=k).float()
        s = torch.zeros_like(c).index_add_(0, assign, x)
        empty = cnt == 0
        c = torch.where(empty[:, None], c, s / cnt.clamp_min(1)[:, None])
    del x
    return c


def nn_dist(x: torch.Tensor, bank: torch.Tensor, *, return_index: bool = False, row_chunk: int = 8192, bank_chunk: int = 16384):
    """Exact 1-NN Euclidean distance (sqrt of clamped squared L2) with chunking over rows and bank."""
    best = torch.full((x.shape[0],), float("inf"), device=x.device)
    best_i = torch.zeros((x.shape[0],), dtype=torch.long, device=x.device)
    bn = bank.square().sum(-1)
    for r0 in range(0, x.shape[0], row_chunk):
        xr = x[r0 : r0 + row_chunk]
        xn = xr.square().sum(-1, keepdim=True)
        for b0 in range(0, bank.shape[0], bank_chunk):
            bb = bank[b0 : b0 + bank_chunk]
            d2 = (xn + bn[b0 : b0 + bank_chunk][None, :] - 2.0 * (xr @ bb.T)).clamp_min(0.0)
            v, i = d2.min(dim=1)
            upd = v < best[r0 : r0 + row_chunk]
            best[r0 : r0 + row_chunk] = torch.where(upd, v, best[r0 : r0 + row_chunk])
            best_i[r0 : r0 + row_chunk] = torch.where(upd, i + b0, best_i[r0 : r0 + row_chunk])
    return (best.sqrt(), best_i) if return_index else best.sqrt()


def kmeans_k_for_budget(dims: list[int], cap: int) -> list[int]:
    """Centroid counts per scale (50/50 bytes, INT8 + fp16 scale per centroid) strictly under cap."""
    empty = pack_container("kmeans_knn", {**{f"q_{i}": np.zeros((d, 0), np.int8) for i, d in enumerate(dims)},
                                          **{f"s_{i}": np.zeros((0,), np.float16) for i in range(len(dims))}})
    remaining = cap - len(empty) - 64
    return [max(1, int((remaining / len(dims)) // (d + 2))) for d in dims]


# ---------------------------------------------------------------------------
# Per-category core (pure compute; used by both the real run and --smoke)
# ---------------------------------------------------------------------------

def run_arms_on_tokens(
    b_toks: list[torch.Tensor],
    t_toks: list[torch.Tensor],
    labels: np.ndarray,
    masks: np.ndarray,
    valid_loc: np.ndarray,
    device: torch.device,
    *,
    arch: str = "b14",
    cat_seed: int = ROOT_SEED,
    keep_maps_for: set[str] | None = None,
    arms: set[str] | list[str] | tuple[str, ...] | None = None,
    nn_row_chunk: int = 8192,
    nn_bank_chunk: int = 16384,
    score_batch: int = 16,
    knn_score_batch: int = 8,
    bank_score_batch: int = 32,
) -> dict[str, Any]:
    keep_maps_for = keep_maps_for or set()
    selected_arms = parse_arms(arms, arch=arch)
    if selected_arms is None:
        effective_arms = set(VALID_ARMS[arch])
    else:
        needed_for_maps = {tag.rsplit("_", 1)[0] for tag in (keep_maps_for - REFERENCE_TAGS)} & set(VALID_ARMS[arch])
        effective_arms = selected_arms | needed_for_maps

    def want(method: str) -> bool:
        return method in effective_arms

    def _clear_cuda() -> None:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    n_test = int(t_toks[0].shape[0])
    ev = ExtendedLocalization(masks[valid_loc] if not valid_loc.all() else masks).on_device(device)
    spectra = [fit_pca_spectrum(b, device=device) for b in b_toks]
    mus64, covs64 = zip(*[compute_build_cov_f64(b, device=device) for b in b_toks])
    mus64, covs64 = list(mus64), list(covs64)
    mus16 = [m.to(torch.float16) for m in mus64]
    dims = [int(sp.dim) for sp in spectra]
    _clear_cuda()
    rows: list[dict[str, Any]] = []
    maps_by_tag: dict[str, np.ndarray] = {}
    lossless_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    extras: dict[str, Any] = {}

    def record(method: str, b_label: str, maps_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]], raw_bytes: int,
               *, payload: bytes | None = None, seed: int = 0, cols=(None, None), encode_ms: float = float("nan"),
               note: str = "", uncapped: bool = False) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        scores, maps = maps_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / max(n_test, 1)
        met = evaluate_predictions(labels, masks, scores, maps, device, evaluator=ev)
        maps_np = maps.detach().float().cpu().numpy()
        tag = f"{method}_{b_label}"
        if tag in keep_maps_for and seed == 0:
            maps_by_tag[tag] = maps_np
        cap = budget_bytes(b_label)
        ll = lossless_sizes(payload) if payload is not None else {"zip_kib": float("nan"), "zstd_kib": float("nan"), "lzma_kib": float("nan")}
        rows.append({
            "method": method, "budget": b_label, "seed": seed, "arch": arch,
            "raw_bytes": int(raw_bytes), "raw_kib": raw_bytes / KIB, **ll,
            "under_cap": uncapped or (cap is None) or (raw_bytes <= cap),
            "capped": (not uncapped) and (cap is not None),
            "cols_392": cols[0], "cols_784": cols[1] if len(cols) > 1 else None,
            "encode_ms": encode_ms, "score_ms_per_img": ms, "all_finite": bool(np.isfinite(maps_np).all()),
            "aupro_05_pct": 100.0 * float(met["aupro_05"]), "aupro_30_pct": 100.0 * float(met["aupro_30"]),
            "small_aupro_05_pct": None if met.get("small_aupro_05") is None else 100.0 * float(met["small_aupro_05"]),
            "pixel_ap_pct": 100.0 * float(met["pixel_ap"]),
            "image_auroc_pct": None if met.get("image_auroc") is None else 100.0 * float(met["image_auroc"]),
            "note": note,
        })

    def bank_maps(payload: bytes, toks=None):
        ld = load_class_bank(payload, device, compute_diagnostics=False)
        return lambda: score_multiscale_bank(toks if toks is not None else t_toks, ld, device, batch_size=bank_score_batch)

    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        return out, (time.perf_counter() - t0) * 1000.0

    if arch == "s14":
        if want("s14_S2_gptq4"):
            for b_label in S14_BUDGETS["s14_S2_gptq4"]:
                enc, ms = timed(lambda b=b_label: encode_stage7_bank(spectra, covs64, "S2", budget_bytes(b)))
                record("s14_S2_gptq4", b_label, bank_maps(enc["payload"]), enc["raw_bytes"], payload=enc["payload"], cols=enc["cols_per_scale"], encode_ms=ms)
        if want("s14_Bplus_int8"):
            for b_label in S14_BUDGETS["s14_Bplus_int8"]:
                enc = encode_stage7_bank(spectra, None, "B0", budget_bytes(b_label))
                record("s14_Bplus_int8", b_label, bank_maps(enc["payload"]), enc["raw_bytes"], payload=enc["payload"], cols=enc["cols_per_scale"])
        if want("s14_C0_dct4"):
            for b_label in S14_BUDGETS["s14_C0_dct4"]:
                enc = encode_class_bank(spectra, SubspaceCodecConfig(budget_bytes=budget_bytes(b_label)))
                record("s14_C0_dct4", b_label, bank_maps(enc["payload"]), enc["raw_bytes"], payload=enc["payload"], cols=enc["cols_per_scale"])
        return {"rows": rows, "maps_by_tag": maps_by_tag, "lossless_rows": lossless_rows, "reference_rows": reference_rows, "extras": extras}

    # --- reference banks (FP16 top, S2 @64k/full) for paired bootstrap & lossless sizes -----------------
    for method, b_label in LOSSLESS_SPECS:
        arm = {"top_fp16": "top_fp16_full", "Bplus_int8": "B0", "C0_dct4": "C0", "S2_gptq4": "S2"}[method]
        enc = encode_stage7_bank(spectra, covs64 if arm == "S2" else None, arm, budget_bytes(b_label))
        lossless_rows.append({"method": method, "budget": b_label, "raw_kib": enc["raw_bytes"] / KIB, **lossless_sizes(enc["payload"])})
        tag = f"{method}_{b_label}"
        if tag in keep_maps_for or tag in REFERENCE_TAGS:
            scores, maps = score_multiscale_bank(t_toks, load_class_bank(enc["payload"], device, compute_diagnostics=False), device, batch_size=bank_score_batch)
            if tag in keep_maps_for:
                maps_by_tag[tag] = maps.detach().float().cpu().numpy()
            if tag in REFERENCE_TAGS:
                # Same-run re-score of a PUBLISHED arm: measures cross-GPU drift (e.g. T4/RTX run vs L4 Stage 1/7 CSVs)
                met = evaluate_predictions(labels, masks, scores, maps, device, evaluator=ev)
                reference_rows.append({
                    "method": method, "budget": b_label, "raw_kib": enc["raw_bytes"] / KIB,
                    "aupro_05_pct": 100.0 * float(met["aupro_05"]), "aupro_30_pct": 100.0 * float(met["aupro_30"]),
                    "pixel_ap_pct": 100.0 * float(met["pixel_ap"]),
                    "image_auroc_pct": None if met.get("image_auroc") is None else 100.0 * float(met["image_auroc"]),
                })

    # --- A0+: new small budgets for the SC203 codecs ----------------------------------------------------
    for method, arm in (("S2_gptq4", "S2"), ("C0_dct4", "C0"), ("Bplus_int8", "B0")):
        if not want(method):
            continue
        for b_label in B14_BUDGETS[method]:
            if b_label in ("64k", "full"):
                continue
            enc, ms = timed(lambda a=arm, b=b_label: encode_stage7_bank(spectra, covs64 if a == "S2" else None, a, budget_bytes(b)))
            record(method, b_label, bank_maps(enc["payload"]), enc["raw_bytes"], payload=enc["payload"], cols=enc["cols_per_scale"], encode_ms=ms)

    # --- A1-A3 -----------------------------------------------------------------------------------------
    if want("mean_only"):
        pay, fns = arm_mean_only(mus16)
        record("mean_only", "fixed", lambda fns=fns: fuse_raw_maps([score_tokens(t, f, device, batch=score_batch) for t, f in zip(t_toks, fns, strict=True)], FUSION_WEIGHTS), len(pay), payload=pay)
    if want("diag_gauss"):
        pay, fns = arm_diag_gauss(mus16, covs64)
        record("diag_gauss", "fixed", lambda fns=fns: fuse_raw_maps([score_tokens(t, f, device, batch=score_batch) for t, f in zip(t_toks, fns, strict=True)], FUSION_WEIGHTS), len(pay), payload=pay)
    if want("maha_lw"):
        (pay, fns, rhos), ms = timed(lambda: arm_maha_lw(b_toks, mus64, covs64, mus16, device))
        extras["lw_rho"] = rhos
        record("maha_lw", "fixed", lambda fns=fns: fuse_raw_maps([score_tokens(t, f, device, batch=score_batch) for t, f in zip(t_toks, fns, strict=True)], FUSION_WEIGHTS), len(pay), payload=pay, encode_ms=ms)
        del pay, fns
        _clear_cuda()

    # --- A4 LW-weighted minor ----------------------------------------------------------------------------
    if want("lw_minor"):
        for b_label in B14_BUDGETS["lw_minor"]:
            out = encode_lw_minor(spectra, covs64, b_label)
            ld = load_class_bank(out["enc"]["payload"], device, compute_diagnostics=False)

            def _lw_maps(ld=ld, ws=out["weights"]):
                raws = []
                for t, head, w in zip(t_toks, ld["heads"], ws, strict=True):
                    wt = torch.as_tensor(w.astype(np.float32), device=device)
                    q, mu = head["Q"], head["mu"]
                    raws.append(score_tokens(t, lambda x, q=q, mu=mu, wt=wt: (((x - mu) @ q).square() * wt).sum(-1), device, batch=score_batch))
                return fuse_raw_maps(raws, FUSION_WEIGHTS)
            record("lw_minor", b_label, _lw_maps, out["raw_bytes"], payload=out["payload_for_lossless"], cols=out["enc"]["cols_per_scale"])

    # --- A5 fair top competitor + FP32 oracle at the same column count ------------------------------------
    if want("top_S2") or want("top_fp32_matched"):
        for b_label in B14_BUDGETS["top_S2"]:
            if not want("top_S2") and b_label not in ("full", "128k", "64k"):
                continue
            enc, ms = timed(lambda b=b_label: encode_top_s2(spectra, covs64, b))
            if want("top_S2"):
                record("top_S2", b_label, bank_maps(enc["payload"]), enc["raw_bytes"], payload=enc["payload"], cols=enc["cols_per_scale"], encode_ms=ms)
            if want("top_fp32_matched") and b_label in ("full", "128k", "64k"):
                heads = [{"mu": sp.mu.to(device), "Q": sp.evecs[:, :m].to(device), "side": "top", "dim": sp.dim, "m": m, "codec": "fp32"}
                         for sp, m in zip(spectra, enc["cols_per_scale"], strict=True)]
                fp32_bytes = sum(4 * sp.dim * (m + 1) for sp, m in zip(spectra, enc["cols_per_scale"], strict=True))
                record("top_fp32_matched", b_label, lambda h=heads: fuse_raw_maps([score_single_scale_tokens(t, hh, device, batch_size=bank_score_batch) for t, hh in zip(t_toks, h, strict=True)], FUSION_WEIGHTS),
                       fp32_bytes, cols=enc["cols_per_scale"], uncapped=True,
                       note="oracle: FP32 top basis at top_S2 column count, bytes not capped")

    # --- A6 PatchCore-style ceilings ------------------------------------------------------------------
    for method, frac in (("coreset1pct_knn", CORESET_FRAC), ("rand10pct_knn", RAND_FRAC)):
        if not want(method):
            continue
        banks = []
        t0 = time.perf_counter()
        for s, b in enumerate(b_toks):
            fb = flat_tokens(b)
            n_sel = max(1, int(math.ceil(frac * fb.shape[0])))
            if method == "coreset1pct_knn":
                idx = jl_greedy_coreset_indices(fb, n_sel, device=device, seed=cat_seed + s)
            else:
                g = torch.Generator().manual_seed(int(cat_seed + 100 + s))
                idx = torch.randperm(fb.shape[0], generator=g)[:n_sel].sort().values
            banks.append(fb[idx].to(torch.float16))
        ms = (time.perf_counter() - t0) * 1000.0
        pay = pack_container(method, {f"bank_{i}": bk.numpy() for i, bk in enumerate(banks)})

        def _knn_maps(bks=banks):
            raws = []
            for t, bk in zip(t_toks, bks, strict=True):
                bk_dev = bk.to(device, torch.float32)  # one host->device copy per scale, not per batch
                raws.append(score_tokens(t, lambda x, b=bk_dev: nn_dist(x, b, row_chunk=nn_row_chunk, bank_chunk=nn_bank_chunk), device, batch=knn_score_batch))
                del bk_dev
                _clear_cuda()
            return fuse_raw_maps(raws, FUSION_WEIGHTS)
        # Lossless sizes are skipped for these multi-MB uncapped anchors (LZMA-9e would dominate runtime)
        record(method, "fixed", _knn_maps, len(pay), payload=None, cols=[int(bk.shape[0]) for bk in banks], encode_ms=ms)
        del pay, banks
        _clear_cuda()

    # --- A7 k-means kNN at matched bytes --------------------------------------------------------------
    if want("kmeans_knn"):
        for b_label in B14_BUDGETS["kmeans_knn"]:
            cap = budget_bytes(b_label)
            seeds = KMEANS_SEEDS_AT_64K if b_label == "64k" else (0,)
            for sd in seeds:
                ks = kmeans_k_for_budget(dims, cap)
                t0 = time.perf_counter()
                cents = [
                    kmeans_centroids(
                        flat_tokens(b), k, device=device, seed=cat_seed + 1000 * (sd + 1) + s,
                        row_chunk=nn_row_chunk, bank_chunk=nn_bank_chunk,
                    )
                    for s, (b, k) in enumerate(zip(b_toks, ks, strict=True))
                ]
                arrays, deq = {}, []
                for i, c in enumerate(cents):
                    q, sc = quantize_int8_columns(c.T.cpu())
                    arrays[f"q_{i}"], arrays[f"s_{i}"] = q, sc
                    deq.append(dequantize_int8_columns(q, sc, device).T.contiguous())
                del cents
                pay = pack_container("kmeans_knn", arrays)
                while len(pay) > cap and any(a.shape[1] > 0 for k_, a in arrays.items() if k_.startswith("q_")):
                    # never exceed the cap (drop one centroid from the larger scale)
                    j = int(np.argmax([a.shape[1] for k_, a in sorted(arrays.items()) if k_.startswith("q_")]))
                    arrays[f"q_{j}"], arrays[f"s_{j}"] = arrays[f"q_{j}"][:, :-1], arrays[f"s_{j}"][:-1]
                    deq[j] = deq[j][:-1]
                    pay = pack_container("kmeans_knn", arrays)
                ms = (time.perf_counter() - t0) * 1000.0
                record(
                    "kmeans_knn", b_label,
                    lambda dq=deq: fuse_raw_maps(
                        [score_tokens(t, lambda x, c=c: nn_dist(x, c, row_chunk=nn_row_chunk, bank_chunk=nn_bank_chunk), device, batch=knn_score_batch)
                         for t, c in zip(t_toks, dq, strict=True)],
                        FUSION_WEIGHTS,
                    ),
                    len(pay), payload=pay, seed=sd, cols=[int(d.shape[0]) for d in deq], encode_ms=ms,
                )
                del deq, pay
            _clear_cuda()

    # --- A8 single-scale S2 -----------------------------------------------------------------------------
    for method, s in (("S2_784only", 1), ("S2_392only", 0)):
        if not want(method):
            continue
        for b_label in B14_BUDGETS[method]:
            enc, ms = timed(lambda b=b_label, s=s: encode_single_scale_s2(spectra[s], covs64[s], b))
            ld = load_class_bank(enc["payload"], device, compute_diagnostics=False)
            cols = [0, enc["cols_per_scale"][0]] if s == 1 else [enc["cols_per_scale"][0], 0]
            record(method, b_label, lambda ld=ld, s=s: score_multiscale_bank([t_toks[s]], ld, device, batch_size=bank_score_batch), enc["raw_bytes"],
                   payload=enc["payload"], cols=cols, encode_ms=ms)

    return {"rows": rows, "maps_by_tag": maps_by_tag, "lossless_rows": lossless_rows, "reference_rows": reference_rows, "extras": extras}


# ---------------------------------------------------------------------------
# Real-data driver
# ---------------------------------------------------------------------------

def _file_sha256(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _write_json_atomic(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def process_category(dataset: str, category: str, args, encoder, device, ckpt: AtomicDriveCheckpoint, out_dir: Path, contrasts) -> dict[str, Any]:
    from sc203_bplus.features import extract_single_pass_features

    pp = DATASET_SOURCES[dataset]["preprocessing"]
    manifest_file = args.manifests_dir / dataset / f"{category}.json"
    runner_sha = _file_sha256(Path(__file__).resolve())
    unit = f"stage8_{args.arch}/{dataset}__{category}"
    selected_arms = getattr(args, "selected_arms", None)
    key = {"protocol": PROTOCOL, "runner_sha256": runner_sha, "arch": args.arch, "ds": dataset, "cat": category,
           "pp": pp, "mask_geom": expected_mask_geometry(dataset), "split_sha256": _file_sha256(manifest_file),
           "n_boot": args.bootstrap, "root_seed": ROOT_SEED,
           "runtime_fingerprint_sha256": args.runtime_fp["fingerprint_sha256"]}
    if selected_arms is not None and selected_arms != set(VALID_ARMS[args.arch]):
        key["arms"] = sorted(selected_arms)
    boot_path = out_dir / "checkpoints" / f"boot_{args.arch}" / f"{dataset}__{category}.npz"
    cached = ckpt.load(unit, key)
    if cached is not None and (not contrasts or boot_path.is_file()):
        if contrasts:
            cached["boot_record"]["deltas"] = load_category_boot_npz(boot_path, cached["boot_sha256"])
        print(f"[SKIP DONE] {args.arch} {dataset}/{category}", flush=True)
        return cached

    t0 = time.perf_counter()
    sp = load_locked_manifest_split(manifest_file, args.datasets_dir / dataset, preprocessing=pp)
    build_paths, test_paths = sp["splits"]["build"]["paths"], sp["splits"]["test"]["paths"]
    test_ids = sp["splits"]["test"].get("ids") or [p.relative_to(args.datasets_dir / dataset).as_posix() for p in test_paths]
    tmp_root = Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
    tmp = tmp_root / f"tmp_stage8_{args.arch}" / f"{dataset}__{category}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    low_vram = bool(getattr(args, "low_vram", False))
    extract_batch = getattr(args, "extract_batch", None)
    if extract_batch is None:
        extract_batch = 2 if low_vram else 4
    nn_row_chunk = 4096 if low_vram else 8192
    nn_bank_chunk = 8192 if low_vram else 16384
    bank_score_batch = 16 if low_vram else 32
    print(f"\n>>> [STAGE 8 {args.arch}] {dataset}/{category} (build={len(build_paths)}, test={len(test_paths)})", flush=True)
    bf = extract_single_pass_features(build_paths, encoder, device, pp, batch_size=extract_batch, include_v1_v2=False, memmap_dir=tmp / "build")
    tf = extract_single_pass_features(test_paths, encoder, device, pp, batch_size=extract_batch, include_v1_v2=False, memmap_dir=tmp / "test")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cat_seed = ROOT_SEED + int.from_bytes(sha256(f"{dataset}:{category}".encode()).digest()[:3], "little")
    res = run_arms_on_tokens([bf["sub_392"], bf["sub_784"]], [tf["sub_392"], tf["sub_784"]], sp["labels"], sp["masks"],
                             sp["valid_loc"], device, arch=args.arch, cat_seed=cat_seed,
                             keep_maps_for={c["tag_a"] for c in contrasts} | {c["tag_b"] for c in contrasts},
                             arms=selected_arms, nn_row_chunk=nn_row_chunk, nn_bank_chunk=nn_bank_chunk,
                             score_batch=16, knn_score_batch=8, bank_score_batch=bank_score_batch)
    for r in res["rows"] + res["lossless_rows"] + res["reference_rows"]:
        r.update({"dataset": dataset, "category": category, "subset": "all",
                  "gpu_tier": args.runtime_fp["gpu_tier"], "gpu_name": args.runtime_fp["gpu_name"]})
    boot_sha, boot_meta = None, None
    if contrasts:
        b = compute_category_bootstrap_vectors(dataset, category, sp["masks"], sp["labels"], res["maps_by_tag"], contrasts,
                                               valid_loc=sp["valid_loc"], image_ids=test_ids, n_resamples=args.bootstrap, root_seed=ROOT_SEED)
        boot_sha = save_category_boot_npz(boot_path, b["deltas"])
        boot_meta = {k: b[k] for k in ("dataset", "category", "cat_seed", "n_resamples", "n_valid_loc_images", "image_order_sha256", "per_cat_meta")}
    payload = {"dataset": dataset, "category": category, "rows": res["rows"], "lossless_rows": res["lossless_rows"],
               "reference_rows": res["reference_rows"], "extras": res["extras"], "total_sec": time.perf_counter() - t0, "boot_sha256": boot_sha, "boot_record": boot_meta}
    ckpt.save(unit, key, payload)
    del bf, tf, res
    gc.collect()  # release memmap handles before deleting their files (required on Windows)
    shutil.rmtree(tmp, ignore_errors=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if contrasts:
        payload["boot_record"] = dict(boot_meta, deltas=load_category_boot_npz(boot_path, boot_sha))
    print(f"    [SAVED] {dataset}/{category} in {payload['total_sec']:.1f}s", flush=True)
    return payload


def run(args) -> None:
    from sc203_bplus.features import load_dinov2_encoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_arms = parse_arms(getattr(args, "arms", None), arch=args.arch)
    args.selected_arms = selected_arms
    rt = get_runtime_fingerprint(device)
    if rt["gpu_tier"] not in SUPPORTED_TIERS and not args.allow_unsupported_device:
        raise RuntimeError(f"Stage 8 supports NVIDIA L4 or Tesla T4 (got {rt['gpu_name']}); pass --allow-unsupported-device for tests")
    args.runtime_fp = rt
    # Team convention (Stage 7): non-L4 outputs live in their own folder and never mix with L4 results
    if getattr(args, "out_dir", None) is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = args.drive_out / OUT_SUBDIR / "raw_csv" / stage8_out_dirname(rt["gpu_tier"], getattr(args, "gpu_label", None))
    low_vram = bool(getattr(args, "low_vram", False))
    extract_batch = getattr(args, "extract_batch", None)
    if extract_batch is None:
        extract_batch = 2 if low_vram else 4
    print(f"[STAGE 8] GPU={rt['gpu_name']} tier={rt['gpu_tier']} low_vram={low_vram} extract_batch={extract_batch} -> {out_dir}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints")
    all_contrasts = contrasts_from_pairs(B14_CONTRASTS) if args.arch == "b14" else []
    contrasts = filter_contrasts(all_contrasts, selected_arms)
    encoder = load_dinov2_encoder(args.arch, device, max_block=8)
    cats = [(ds, c) for ds in ("mvtec_ad", "visa") for c in DATASET_SOURCES[ds]["categories"]]
    if args.only:
        cats = [x for x in cats if f"{x[0]}/{x[1]}" in set(args.only)]
    results = [process_category(ds, c, args, encoder, device, ckpt, out_dir, contrasts) for ds, c in cats]
    rows = [r for res in results for r in res["rows"]]
    is_partial_arms = selected_arms is not None and selected_arms != set(VALID_ARMS[args.arch])
    if args.only or is_partial_arms:
        # Debug / partial-arm subset: never clobber the canonical 27-class files on Drive
        _write_csv(out_dir / "subset" / f"stage8_subset_per_cat_{args.arch}.csv", rows)
        print(
            f"[STAGE 8 SUBSET DONE] {len(results)} classes (only={bool(args.only)}, partial_arms={is_partial_arms}) -> {out_dir / 'subset'}",
            flush=True,
        )
        return
    _write_csv(out_dir / f"stage8_dev27_per_cat_{args.arch}.csv", rows)
    if args.arch == "b14":
        _write_csv(out_dir / "stage8_lossless_sizes.csv", [r for res in results for r in res["lossless_rows"]])
        _write_csv(out_dir / "stage8_reference_rows.csv", [r for res in results for r in res.get("reference_rows", [])])
        if len(results) == 27 and contrasts:
            summary = aggregate_dev27_bootstrap([res["boot_record"] for res in results], contrasts)
            _write_json_atomic(out_dir / "stage8_dev27_bootstrap.json", summary)
    # merged file consumed by tier0_tables_figs.py
    merged = []
    for a in ("b14", "s14"):
        p = out_dir / f"stage8_dev27_per_cat_{a}.csv"
        if p.is_file():
            with p.open(encoding="utf-8") as fh:
                merged += list(csv.DictReader(fh))
    _write_csv(out_dir / "stage8_dev27_per_cat.csv", merged)
    meta = {
        "protocol": PROTOCOL,
        "runtime": rt,
        "gpu_name": rt["gpu_name"],
        "gpu_tier": rt["gpu_tier"],
        "gpu_label": getattr(args, "gpu_label", None),
        "low_vram": low_vram,
        "extract_batch": extract_batch,
        "arms": sorted(selected_arms) if selected_arms is not None else "all",
        "runner_sha256": _file_sha256(Path(__file__).resolve()),
        "arch": args.arch,
        "n_categories": len(results),
        "total_sec": sum(r["total_sec"] for r in results),
    }
    _write_json_atomic(out_dir / f"stage8_meta_{args.arch}.json", meta)
    print(f"[STAGE 8 DONE] arch={args.arch} classes={len(results)} -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# --smoke: synthetic CPU end-to-end check of every arm, cap and the bootstrap plumbing
# ---------------------------------------------------------------------------

def synthetic_category(seed: int, *, dim: int = 48, n_build: int = 12, n_test: int = 10, grids=(4, 8)):
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(dim, dim, generator=g))[0]
    # Flat DINOv2-like spectrum: 99% variance needs > D/2 directions, so the adaptive side is 'minor'
    n_hi = (2 * dim) // 3
    scales = torch.cat([torch.linspace(1.6, 0.6, n_hi), torch.full((dim - n_hi,), 0.02)])

    def tokens(n, grid, anomal=None):
        z = torch.randn(n, grid * grid, dim, generator=g) * scales
        x = z @ basis.T + 1.0
        if anomal is not None:
            x = x + anomal
        return x.to(torch.float16)

    labels = np.array([0] * (n_test // 2) + [1] * (n_test - n_test // 2), dtype=np.int64)
    masks = np.zeros((n_test, 224, 224), dtype=np.uint8)
    t_toks = []
    for gi, grid in enumerate(grids):
        bump = torch.zeros(n_test, grid * grid, dim)
        for i in np.where(labels == 1)[0]:
            cell = (i * 3) % (grid * grid)
            bump[i, cell] = 4.0 * basis[:, -1]
            if gi == len(grids) - 1:
                r, c = divmod(cell, grid)
                h = 224 // grid
                masks[i, r * h : (r + 1) * h, c * h : (c + 1) * h] = 1
        t_toks.append(tokens(n_test, grid, bump))
    for i in np.where(labels == 1)[0]:
        if masks[i].sum() == 0:
            masks[i, :8, :8] = 1
    b_toks = [tokens(n_build, grid) for grid in grids]
    return b_toks, t_toks, labels, masks, np.ones(n_test, dtype=bool)


def run_smoke(n_boot: int = 200) -> dict[str, Any]:
    device = torch.device("cpu")
    contrasts = contrasts_from_pairs(B14_CONTRASTS)
    keep = {c["tag_a"] for c in contrasts} | {c["tag_b"] for c in contrasts}
    records, all_rows, n_ref = [], [], 0
    for ds, cat in (("mvtec_ad", "syn_a"), ("visa", "syn_b")):
        b_toks, t_toks, labels, masks, vl = synthetic_category(int.from_bytes(sha256(f"{ds}:{cat}".encode()).digest()[:2], "little"))
        res = run_arms_on_tokens(b_toks, t_toks, labels, masks, vl, device, keep_maps_for=keep)
        res14 = run_arms_on_tokens(b_toks, t_toks, labels, masks, vl, device, arch="s14")
        for r in res["rows"] + res14["rows"]:
            r.update({"dataset": ds, "category": cat})
        all_rows += res["rows"] + res14["rows"]
        n_ref += len(res["reference_rows"])
        b = compute_category_bootstrap_vectors(ds, cat, masks, labels, res["maps_by_tag"], contrasts, valid_loc=vl,
                                               image_ids=[f"img{i}" for i in range(len(labels))], n_resamples=n_boot)
        records.append({**b})
    summary = aggregate_dev27_bootstrap(records, contrasts, mvtec_cats=("syn_a",), visa_cats=("syn_b",))
    bad_cap = [r for r in all_rows if not r["under_cap"]]
    non_finite = [r for r in all_rows if not r["all_finite"]]
    methods = sorted({(r["method"], r["budget"]) for r in all_rows})
    report = {"n_rows": len(all_rows), "n_method_budget": len(methods), "over_cap": len(bad_cap), "non_finite": len(non_finite),
              "n_contrasts": len(summary), "n_reference_rows": n_ref, "methods": [f"{m}@{b}" for m, b in methods]}
    print(json.dumps(report, indent=2), flush=True)
    if bad_cap or non_finite or len(summary) != len(contrasts) or n_ref != 2 * 3:  # 2 cats x (top_fp16 full, S2 64k, S2 full)
        raise SystemExit("SMOKE FAILED")
    print("[SMOKE OK]", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 8 SC203 baseline package runner")
    ap.add_argument("--arch", choices=("b14", "s14"), default="b14")
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--out-dir", type=Path, default=None, help="absolute override of the output folder")
    ap.add_argument("--gpu-label", type=str, default=None, help="folder label when GPU tier is not L4/T4 (e.g. rtx5050)")
    ap.add_argument("--low-vram", action="store_true", help="halve chunk/batch sizes for <= 8 GB VRAM GPUs")
    ap.add_argument("--extract-batch", type=int, default=None, help="override feature extraction batch size")
    ap.add_argument("--arms", nargs="+", default=None, help="optional subset of method ids to run (default: all)")
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--only", nargs="*", default=None, help="subset like mvtec_ad/bottle visa/candle")
    ap.add_argument("--allow-unsupported-device", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="CPU synthetic end-to-end check (no data, no timm)")
    args = ap.parse_args(argv)
    if args.extract_batch is not None and args.extract_batch < 1:
        ap.error("--extract-batch must be >= 1")
    if args.arms is not None:
        try:
            parse_arms(args.arms, arch=args.arch)
        except ValueError as exc:
            ap.error(str(exc))
    if args.smoke:
        run_smoke()
        return
    run(args)


if __name__ == "__main__":
    main()
