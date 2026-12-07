"""Stage 7 (SC203 B+ / v3 Optimization Suite, Plan V3.1 — Strictly Additive).

Implements the Codex-vetted V3.1 evaluation protocol without altering any file
hashed in `stage4_lock_manifest.json`:
- Modes: `--mode {preflight, pilot, dev27, postlock}`
- Arms (`K = 6` + `top_fp16_full` reference):
  - `C0`: v3 lock v1 (2D-DCT + absmax +/-7 + QR)
  - `C1`: v3 left-DCT only + absmax +/-7 + QR
  - `S1`: `C1` + per-column MSE-optimal INT4 clipping (alpha grid 1.00..0.60, FP16 scale)
  - `S2`: `C1` + leakage-aware GPTQ (`actorder`, `B=1` vectorized float64, `R^T R = H_p^-1`, gamma=0.01)
  - `B0`: B+ lock v1 (INT8 + QR)
  - `B1`: B+ INT8 with QR disabled (`use_qr=False`) — D-05 ablation only
- Exact `float64` two-pass sample covariance from raw build tokens (`compute_build_cov_f64`)
- Pre-QR `sigma_min(W)` & post-QR production `tr(Q^T C_build Q)` spectral-energy audit
- Per-category deterministic `AtomicDriveCheckpoint` storing bootstrap replicate vectors
  (reproducible CI on resume with zero stored anomaly maps)
- Replicate-aligned Dev-27 equal-macro (`0.5 * MVTec + 0.5 * VisA`) Bonferroni 97.5% CI
  + V3.1 promotion gates, tie-breaker (`S2 - S1 >= +0.10 pp`), and `stage7_lock_v2_manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import torch

from sc203_bplus.checkpointing import AtomicDriveCheckpoint, stable_dict_hash
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    _find_category_dir,
    expected_mask_geometry,
    load_locked_manifest_split,
    load_mvtec_ad2_split,
    load_mvtec_loco_split,
)
from sc203_bplus.metrics import (
    ExtendedLocalization,
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    evaluate_predictions,
)
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    allocate_columns_for_budget,
    dct2_matrix,
    dequantize_int8_columns,
    deserialize_class_bank,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
    select_basis,
    serialize_class_bank,
    unpack_dequant_int4_columns,
)

# ---------------------------------------------------------------------------
# Locked Protocol V3.1 Constants & Thresholds
# ---------------------------------------------------------------------------

PROTOCOL_V31_VERSION = "sc203-stage7-v3.1-2026-12"
ROOT_SEED = 20307
S2_GAMMA = 0.01
S1_ALPHA_GRID: tuple[float, ...] = (1.00, 0.95, 0.90, 0.80, 0.70, 0.65, 0.60)
BUDGET_SPECS: tuple[tuple[str, int | None], ...] = (
    ("full", None),
    ("128k", 128 * 1024),
    ("64k", 64 * 1024),
)
ARMS: tuple[str, ...] = ("C0", "C1", "S1", "S2", "B0", "B1")
PILOT_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("mvtec_ad", "bottle"),
    ("visa", "candle"),
)

# Pre-locked V3.1 promotion & guardrail thresholds (pp)
PROMOTE_DELTA_64K_PP = 0.30
TIEBREAK_S2_MINUS_S1_PP = 0.10
DATASET_MIN_DELTA_64K_PP = -0.20
BUDGET_128K_MIN_DELTA_PP = -0.10
FULL_VS_C0_CI_LOW_MIN_PP = -0.10
FULL_VS_FP16_OBS_MIN_PP = -0.50
EQUIV_MARGIN_PP = 0.50
MAX_SECONDARY_DROP_PP = 0.30
SIGMA_MIN_GATE = 0.50
C1_ENCODE_SPEEDUP_MIN_PCT = 10.0

LATENCY_WARMUP = 5
LATENCY_REPEATS = 50
ENCODE_BENCH_WARMUP = 3
ENCODE_BENCH_REPEATS = 15
MIN_TMP_FREE_BYTES = 2 * (1024 ** 3)


def _arm_budgets(arm: str) -> tuple[tuple[str, int | None], ...]:
    if arm == "top_fp16_full":
        return (("full", None),)
    return BUDGET_SPECS


def _tag_name(arm: str, budget_label: str) -> str:
    if arm == "top_fp16_full":
        return "top_fp16_full"
    return f"{arm}_{budget_label}"


def _locked_contrasts() -> list[dict[str, str]]:
    """All prespecified paired contrasts for Stage 7 Dev-27 evaluation."""
    contrasts: list[dict[str, str]] = [
        {"name": "PROMOTE_64k_S1_vs_C0", "tag_a": "S1_64k", "tag_b": "C0_64k", "family": "promote_k2", "budget": "64k"},
        {"name": "PROMOTE_64k_S2_vs_C0", "tag_a": "S2_64k", "tag_b": "C0_64k", "family": "promote_k2", "budget": "64k"},
    ]
    for b_lbl, _ in BUDGET_SPECS:
        if b_lbl != "64k":
            contrasts.append({"name": f"GUARD_{b_lbl}_S1_vs_C0", "tag_a": f"S1_{b_lbl}", "tag_b": f"C0_{b_lbl}", "family": "guardrail", "budget": b_lbl})
            contrasts.append({"name": f"GUARD_{b_lbl}_S2_vs_C0", "tag_a": f"S2_{b_lbl}", "tag_b": f"C0_{b_lbl}", "family": "guardrail", "budget": b_lbl})
        contrasts.extend([
            {"name": f"MECH_{b_lbl}_S1_vs_C1", "tag_a": f"S1_{b_lbl}", "tag_b": f"C1_{b_lbl}", "family": "mechanism", "budget": b_lbl},
            {"name": f"MECH_{b_lbl}_S2_vs_C1", "tag_a": f"S2_{b_lbl}", "tag_b": f"C1_{b_lbl}", "family": "mechanism", "budget": b_lbl},
            {"name": f"HEAD2HEAD_{b_lbl}_S2_vs_S1", "tag_a": f"S2_{b_lbl}", "tag_b": f"S1_{b_lbl}", "family": "head2head", "budget": b_lbl},
            {"name": f"TECH_{b_lbl}_C1_vs_C0", "tag_a": f"C1_{b_lbl}", "tag_b": f"C0_{b_lbl}", "family": "equivalence", "budget": b_lbl},
            {"name": f"ABL_{b_lbl}_B1_vs_B0", "tag_a": f"B1_{b_lbl}", "tag_b": f"B0_{b_lbl}", "family": "ablation_d05", "budget": b_lbl},
        ])
    for arm in ARMS:
        contrasts.append({
            "name": f"FULL_{arm}_vs_top_fp16_full",
            "tag_a": f"{arm}_full",
            "tag_b": "top_fp16_full",
            "family": "fp16_fidelity",
            "budget": "full",
        })
    return contrasts


# ---------------------------------------------------------------------------
# Artifact Resolution, Core Hashing & Path Helpers
# ---------------------------------------------------------------------------


def package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def get_runtime_fingerprint(
    device: torch.device | None = None,
    *,
    gpu_name_override: str | None = None,
    cc_override: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic hardware/software runtime fingerprint and classify L4 vs OTHER."""
    has_cuda = (device is not None and device.type == "cuda") or (device is None and torch.cuda.is_available())
    if gpu_name_override is not None:
        gpu_name = gpu_name_override
    elif has_cuda and torch.cuda.is_available():
        idx = device.index if (device is not None and device.index is not None) else 0
        gpu_name = str(torch.cuda.get_device_name(idx))
    else:
        gpu_name = "CPU-only"

    if cc_override is not None:
        cc_str = cc_override
    elif has_cuda and torch.cuda.is_available():
        idx = device.index if (device is not None and device.index is not None) else 0
        maj, minr = torch.cuda.get_device_capability(idx)
        cc_str = f"sm_{maj}{minr}"
    else:
        cc_str = "cpu"

    upper_name = gpu_name.upper()
    if "NVIDIA L4" in upper_name or (upper_name.endswith(" L4") or upper_name == "L4"):
        gpu_tier = "L4"
    else:
        gpu_tier = "OTHER"

    sdp_info: dict[str, bool | None] = {
        "flash_sdp_enabled": None,
        "mem_efficient_sdp_enabled": None,
        "math_sdp_enabled": None,
    }
    if hasattr(torch.backends, "cuda"):
        for fn_name, key in (
            ("flash_sdp_enabled", "flash_sdp_enabled"),
            ("mem_efficient_sdp_enabled", "mem_efficient_sdp_enabled"),
            ("math_sdp_enabled", "math_sdp_enabled"),
        ):
            fn = getattr(torch.backends.cuda, fn_name, None)
            if callable(fn):
                try:
                    sdp_info[key] = bool(fn())
                except Exception:
                    sdp_info[key] = None

    core_id = {
        "gpu_name": gpu_name,
        "gpu_tier": gpu_tier,
        "compute_capability": cc_str,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }
    return {
        **core_id,
        "sdp_backends": sdp_info,
        "fingerprint_sha256": stable_dict_hash(core_id),
    }


def enforce_supported_runtime(runtime_fp: dict[str, Any], *, allow_unsupported_device: bool = False) -> None:
    """Only allow NVIDIA L4 in production runs unless explicitly overridden for tests."""
    if runtime_fp["gpu_tier"] != "L4" and not allow_unsupported_device:
        raise RuntimeError(
            f"Unsupported execution device {runtime_fp['gpu_name']!r} ({runtime_fp['compute_capability']}). "
            "Stage 7 V3.1 requires NVIDIA L4 GPU on Colab "
            "(pass --allow-unsupported-device only for non-official testing)."
        )


def resolve_stage7_out_dir(
    drive_out: Path,
    runtime_fp: dict[str, Any],
    out_subdir: str | None = None,
) -> Path:
    """Resolve Stage 7 output directory (defaults to `09_stage7_v3_optim`)."""
    del runtime_fp
    if out_subdir:
        return drive_out / out_subdir
    return drive_out / "09_stage7_v3_optim"


def expected_sc3b_raw_bytes(
    *,
    side_mode: str,
    codec: str,
    use_qr: bool,
    cols_392: int,
    cols_784: int,
    full_392: int,
    full_784: int,
    side_392: str,
    side_784: str,
    dim: int = 768,
) -> int:
    """Compute exact deterministic raw byte length of an SC3B container from its ranks and codec metadata."""
    scale_metas: list[dict[str, Any]] = []
    payload_data_bytes = 0
    for m_val, full_m, side in ((cols_392, full_392, side_392), (cols_784, full_784, side_784)):
        m = int(m_val)
        fm = int(full_m)
        k_top = fm if side == "top" else (dim - fm)
        arrays_meta: dict[str, Any] = {
            "mu": {"dtype": "float16", "shape": [dim], "nbytes": dim * 2},
        }
        payload_data_bytes += dim * 2
        if codec == "fp16":
            b_nbytes = dim * m * 2
            arrays_meta["basis"] = {"dtype": "float16", "shape": [dim, m], "nbytes": b_nbytes}
            payload_data_bytes += b_nbytes
        elif codec == "int8":
            b_nbytes = dim * m
            s_nbytes = m * 2
            arrays_meta["basis"] = {"dtype": "int8", "shape": [dim, m], "nbytes": b_nbytes}
            arrays_meta["scales"] = {"dtype": "float16", "shape": [m], "nbytes": s_nbytes}
            payload_data_bytes += b_nbytes + s_nbytes
        elif codec in ("int4_raw", "int4_dct"):
            prows = (dim + 1) // 2
            b_nbytes = prows * m
            s_nbytes = m * 2
            arrays_meta["basis"] = {"dtype": "uint8", "shape": [prows, m], "nbytes": b_nbytes}
            arrays_meta["scales"] = {"dtype": "float16", "shape": [m], "nbytes": s_nbytes}
            payload_data_bytes += b_nbytes + s_nbytes
        else:
            raise ValueError(f"Unsupported codec for SC3B byte formula: {codec}")
        scale_metas.append({
            "dim": dim,
            "m": m,
            "full_m": fm,
            "k_top": k_top,
            "side": side,
            "codec": codec,
            "arrays": arrays_meta,
        })

    header = {
        "v": 1,
        "side_mode": side_mode,
        "codec": codec,
        "use_qr": bool(use_qr),
        "minor_strategy": "contiguous",
        "alloc": "equal",
        "sw": [0.4, 0.6],
        "scales": scale_metas,
        "extra_arrays": {},
    }
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return 8 + len(header_bytes) + payload_data_bytes


def _stage7_tmp_dir(prefix: str, slug: str, *, min_free_bytes: int = MIN_TMP_FREE_BYTES) -> Path:
    """Return an isolated per-process scratch directory on local SSD (Colab `/content` or OS temp)."""
    content_root = Path("/content")
    if content_root.is_dir() and os.access(content_root, os.W_OK):
        base = content_root
    else:
        base = Path(tempfile.gettempdir())
    free_b = shutil.disk_usage(base).free
    if free_b < min_free_bytes:
        raise IOError(
            f"Insufficient scratch disk space at {base}: {free_b / (1024 ** 3):.2f} GiB < "
            f"{min_free_bytes / (1024 ** 3):.2f} GiB required."
        )
    return base / f"{prefix}_{os.getpid()}" / slug


def resolve_unique_artifact(
    drive_out: Path,
    filename: str,
    preferred_relpaths: tuple[str, ...],
    *,
    extra_search_dirs: tuple[str, ...] = ("03_results",),
) -> Path | None:
    """Resolve an existing read-only artifact safely; fail fast on conflicting duplicates."""
    found: list[Path] = []
    seen_real: set[Path] = set()
    for rel in preferred_relpaths:
        cand = drive_out / rel
        if cand.is_file():
            rc = cand.resolve()
            if rc not in seen_real:
                seen_real.add(rc)
                found.append(cand)
    for sdir_rel in extra_search_dirs:
        sdir = drive_out / sdir_rel
        if sdir.is_dir():
            for cand in sorted(sdir.rglob(filename)):
                if cand.is_file():
                    rc = cand.resolve()
                    if rc not in seen_real:
                        seen_real.add(rc)
                        found.append(cand)
    if not found:
        return None
    hashes = {_file_sha256(p): p for p in found}
    if len(hashes) > 1:
        details = ", ".join(f"{p} ({h[:12]})" for h, p in hashes.items())
        raise RuntimeError(f"Ambiguous {filename} candidates with differing SHA-256: {details}")
    return found[0]


def resolve_mpdd_locked_manifest(drive_out: Path, category: str) -> Path:
    """Locate the locked Stage 4 MPDD split manifest strictly read-only; fail fast if missing or conflicting."""
    preferred = (
        f"07_caches_and_checkpoints/manifests_blind/mpdd/{category}.json",
        f"07_caches_and_checkpoints/manifests_blind/{category}.json",
        f"manifests_blind/mpdd/{category}.json",
        f"manifests_blind/{category}.json",
    )
    found: list[Path] = []
    seen_real: set[Path] = set()

    def _accept_mpdd_json(cand: Path) -> bool:
        if not cand.is_file():
            return False
        try:
            doc = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            return False
        return (
            isinstance(doc, dict)
            and str(doc.get("dataset", "")) == "mpdd"
            and str(doc.get("category", "")) == category
            and isinstance(doc.get("records"), list)
            and len(doc["records"]) > 0
        )

    for rel in preferred:
        cand = drive_out / rel
        if _accept_mpdd_json(cand):
            rc = cand.resolve()
            if rc not in seen_real:
                seen_real.add(rc)
                found.append(cand)

    for search_rel in ("07_caches_and_checkpoints/manifests_blind", "manifests_blind"):
        sdir = drive_out / search_rel
        if sdir.is_dir():
            for cand in sorted(sdir.rglob(f"{category}.json")):
                if _accept_mpdd_json(cand):
                    rc = cand.resolve()
                    if rc not in seen_real:
                        seen_real.add(rc)
                        found.append(cand)

    if not found:
        raise FileNotFoundError(
            f"Missing locked Stage 4 MPDD manifest for '{category}' under {drive_out} "
            "(checked 07_caches_and_checkpoints/manifests_blind and manifests_blind). "
            "Refusing to silently generate a new MPDD split in post-lock mode."
        )
    hashes = {_file_sha256(p): p for p in found}
    if len(hashes) > 1:
        details = ", ".join(f"{p} ({h[:12]})" for h, p in hashes.items())
        raise RuntimeError(f"Conflicting MPDD locked manifests for '{category}': {details}")
    return found[0]


STAGE4_INVARIANT_CORE_FILES: tuple[str, ...] = (
    "__init__.py",
    "ablation_heads.py",
    "checkpointing.py",
    "features.py",
    "runners/__init__.py",
    "runners/stage0_setup.py",
    "subspace_codec.py",
)

# Files intentionally updated post-Stage 4 in commit 5e811ba (MVTec mask alignment & cache provenance)
POST_5E811BA_EXPECTED_HASHES: dict[str, str] = {
    "datasets_extra.py": "10086a275d207456d27e040b5aaf988cb589a1ab196958bb4f93f924ba5c66ba",
    "metrics.py": "e22b048c2524bc3efc86bd16bafed5bcab1c6a9a0eac97efd149b93fdb7660dd",
    "runners/stage1_stage2_dev.py": "78487e4ab808932620148f8eccdd8e0fc796a1ff30056c063f22c1bd4bdf5deb",
    "runners/stage2_reaudit_and_b59.py": "047dd44fae6bf78c793a62ab444e3ff371f4395b1c44f8386c39cdcf572824c8",
    "runners/stage3_stage4_blind.py": "cfa5c065e32a9783d311966be2b158fd58c8397c9a315b09c5b32f5766c26169",
}


def verify_stage4_core_hashes(lock_manifest_path: Path) -> dict[str, Any]:
    """Verify 7 Stage-4 invariant core files + 5 post-5e811ba files match expected SHA-256."""
    lock_doc = json.loads(lock_manifest_path.read_text(encoding="utf-8"))
    code_map: dict[str, str] = lock_doc.get("code_sha256", {})
    if not code_map:
        raise ValueError(f"Missing code_sha256 map in {lock_manifest_path}")

    pkg = package_root()
    mismatches: list[dict[str, str]] = []
    verified: dict[str, str] = {}
    n_invariant = 0
    n_post_5e811ba = 0
    for rel, stage4_expected in sorted(code_map.items()):
        fp = pkg / rel
        if rel in STAGE4_INVARIANT_CORE_FILES:
            expected = stage4_expected
            tier = "stage4_invariant"
        elif rel in POST_5E811BA_EXPECTED_HASHES:
            expected = POST_5E811BA_EXPECTED_HASHES[rel]
            tier = "post_5e811ba"
        else:
            expected = stage4_expected
            tier = "stage4_extra"

        if not fp.is_file():
            mismatches.append({"file": rel, "tier": tier, "expected": expected, "actual": "MISSING"})
            continue
        actual = _file_sha256(fp)
        verified[rel] = actual
        if actual != expected:
            mismatches.append({"file": rel, "tier": tier, "expected": expected, "actual": actual})
        elif tier == "stage4_invariant":
            n_invariant += 1
        elif tier == "post_5e811ba":
            n_post_5e811ba += 1

    if mismatches:
        raise RuntimeError(f"Core hash mismatch detected: {mismatches}")

    return {
        "lock_manifest_path": str(lock_manifest_path),
        "lock_manifest_file_sha256": _file_sha256(lock_manifest_path),
        "lock_manifest_declared_sha256": lock_doc.get("lock_manifest_sha256"),
        "n_core_files_verified": len(verified),
        "n_stage4_invariant_matched": n_invariant,
        "n_post_5e811ba_matched": n_post_5e811ba,
        "core_hashes": verified,
        "all_matched": True,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _write_json_atomic(path: Path, doc: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, indent=2, default=str) + "\n").encode("utf-8")
    digest = sha256(raw).hexdigest()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    if sha256(tmp.read_bytes()).hexdigest() != digest:
        tmp.unlink(missing_ok=True)
        raise IOError(f"Read-back SHA-256 mismatch writing {path}")
    tmp.replace(path)
    return digest


# ---------------------------------------------------------------------------
# Pure Float64 Build Covariance & INT4 Quantizers (C1, S1, S2)
# ---------------------------------------------------------------------------


def compute_build_cov_f64(
    tokens: torch.Tensor,
    *,
    device: torch.device | None = None,
    chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact two-pass float64 mean and sample covariance (/(n-1)) from raw build tokens.

    Avoids float32 precision loss from PCASpectrum.mu or PCASpectrum.evecs.
    Returns (mu_f64, cov_f64) on CPU in torch.float64.
    """
    if tokens.ndim == 3:
        flat = tokens.reshape(-1, tokens.shape[-1])
    elif tokens.ndim == 2:
        flat = tokens
    else:
        raise ValueError(f"Expected 2D or 3D tokens, got shape {tuple(tokens.shape)}")
    total_tokens, dim = int(flat.shape[0]), int(flat.shape[1])
    if total_tokens < 2:
        raise ValueError("Covariance requires at least 2 tokens")

    work_dev = device if device is not None else flat.device
    mu = torch.zeros(dim, dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        chunk = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64)
        mu += chunk.sum(dim=0)
    mu /= float(total_tokens)

    cov = torch.zeros((dim, dim), dtype=torch.float64, device=work_dev)
    for start in range(0, total_tokens, chunk_size):
        centered = flat[start : start + chunk_size].to(device=work_dev, dtype=torch.float64) - mu
        cov += centered.T @ centered
    cov /= float(max(total_tokens - 1, 1))
    cov = 0.5 * (cov + cov.T)
    return mu.cpu().contiguous(), cov.cpu().contiguous()


def _pack_int4_signed(q_signed: torch.Tensor, scales_fp16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Pack signed integer [-7, 7] tensor (dim, m) bit-identically to subspace_codec."""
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
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_fp16.cpu().numpy().astype(np.float16))


def quantize_s1_mse_clip_columns(
    v_mat: torch.Tensor,
    *,
    alphas: tuple[float, ...] = S1_ALPHA_GRID,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """S1: Per-column MSE-optimal INT4 clipping over `alphas` with FP16 scale read-back."""
    x = v_mat.float().cpu()
    dim, cols = int(x.shape[0]), int(x.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return (
            np.zeros((packed_rows, 0), dtype=np.uint8),
            np.zeros((0,), dtype=np.float16),
            {"mean_alpha": 1.0, "min_alpha": 1.0, "alpha_counts": {}},
        )

    # Evaluate alphas descending so ties strictly prefer larger alpha
    sorted_alphas = sorted((float(a) for a in alphas), reverse=True)
    x64 = x.to(torch.float64)
    absmax = x.abs().amax(dim=0)  # (cols,)

    best_err = torch.full((cols,), float("inf"), dtype=torch.float64)
    best_q = torch.zeros((dim, cols), dtype=torch.int16)
    best_scales = torch.zeros((cols,), dtype=torch.float16)
    best_alpha = torch.full((cols,), sorted_alphas[0], dtype=torch.float64)

    for alpha in sorted_alphas:
        scales_fp16 = (alpha * absmax / 7.0).clamp_min(1e-7).to(torch.float16)
        s_eff = scales_fp16.float().clamp_min(1e-7)
        q = (x / s_eff[None, :]).round().clamp(-7, 7).to(torch.int16)
        x_hat = q.to(torch.float64) * s_eff.to(torch.float64)[None, :]
        err = (x64 - x_hat).square().sum(dim=0)

        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_q[:, better] = q[:, better]
            best_scales[better] = scales_fp16[better]
            best_alpha[better] = alpha

    packed, sc_np = _pack_int4_signed(best_q, best_scales)
    alpha_vals = [float(a) for a in best_alpha.tolist()]
    counts: dict[str, int] = {}
    for a in alpha_vals:
        key = f"{a:.2f}"
        counts[key] = counts.get(key, 0) + 1
    diag = {
        "mean_alpha": float(np.mean(alpha_vals)),
        "min_alpha": float(np.min(alpha_vals)),
        "alpha_counts": counts,
    }
    return packed, sc_np, diag


def _compute_gptq_upper_inv_factor(h_p: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute exact upper-triangular R in float64 satisfying R^T R = H_p^{-1}."""
    dim = int(h_p.shape[0])
    eye = torch.eye(dim, dtype=torch.float64)
    h_sym = 0.5 * (h_p + h_p.T)
    extra_jitter = 0.0
    for jitter in (0.0, 1e-12, 1e-10, 1e-8):
        try:
            cand = h_sym if jitter == 0.0 else (h_sym + jitter * eye)
            l_mat = torch.linalg.cholesky(cand)
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv = 0.5 * (h_inv + h_inv.T)
            r_mat = torch.linalg.cholesky(h_inv, upper=True)
            extra_jitter = jitter
            return r_mat, extra_jitter
        except RuntimeError:
            continue
    raise RuntimeError("Failed to compute float64 Cholesky inverse factor R for S2 GPTQ")


def quantize_s2_gptq_columns(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    gamma: float = S2_GAMMA,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """S2: Vectorized B=1 float64 GPTQ over left-DCT columns with actorder & fixed absmax FP16 scales."""
    dim, cols = int(u_true.shape[0]), int(u_true.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return (
            np.zeros((packed_rows, 0), dtype=np.uint8),
            np.zeros((0,), dtype=np.float16),
            {
                "overflow_rate": 0.0,
                "boundary_rate": 0.0,
                "gamma": float(gamma),
                "actorder": True,
                "extra_jitter": 0.0,
                "r_diag_min": 1.0,
            },
        )

    c_d_32 = dct2_matrix(dim, dtype=torch.float32)
    v_32 = c_d_32 @ u_true.float().cpu()
    # Exact fixed FP16 scales matching C1 / decoder read-back
    scales_fp16 = (v_32.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
    s_eff = scales_fp16.float().clamp_min(1e-7).to(torch.float64)  # (cols,)

    c_d_64 = dct2_matrix(dim, dtype=torch.float64)
    v_64 = c_d_64 @ u_true.to(device=torch.device("cpu"), dtype=torch.float64)

    cov_cpu = 0.5 * (cov_f64.to(device=torch.device("cpu"), dtype=torch.float64) + cov_f64.to(device=torch.device("cpu"), dtype=torch.float64).T)
    h_mat = c_d_64 @ cov_cpu @ c_d_64.T
    h_mat = 0.5 * (h_mat + h_mat.T)
    damp = float(gamma) * float(torch.trace(cov_cpu).item()) / float(dim)
    if damp <= 0.0:
        damp = 1e-12
    h_mat.diagonal().add_(damp)

    # actorder: descending by diag(H), deterministic tie-break by smaller original DCT index
    diag_h = torch.diagonal(h_mat).tolist()
    perm_list = sorted(range(dim), key=lambda i: (-float(diag_h[i]), i))
    perm = torch.tensor(perm_list, dtype=torch.long)

    h_p = h_mat[perm][:, perm]
    w_p = v_64[perm, :].clone()
    r_mat, extra_jitter = _compute_gptq_upper_inv_factor(h_p)

    q_p = torch.empty((dim, cols), dtype=torch.int16)
    overflow_count = 0
    boundary_count = 0
    total_elems = dim * cols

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
    diag = {
        "overflow_rate": float(overflow_count) / float(max(total_elems, 1)),
        "boundary_rate": float(boundary_count) / float(max(total_elems, 1)),
        "gamma": float(gamma),
        "actorder": True,
        "extra_jitter": float(extra_jitter),
        "r_diag_min": float(torch.diagonal(r_mat).abs().min().item()),
    }
    return packed, sc_np, diag


# ---------------------------------------------------------------------------
# Unified SC3B Bank Encoder (C0, C1, S1, S2, B0, B1, top_fp16_full)
# ---------------------------------------------------------------------------


def _codec_config_for_arm(arm: str, budget_bytes: int | None) -> SubspaceCodecConfig:
    if arm == "top_fp16_full":
        return SubspaceCodecConfig(side_mode="top", codec="fp16", use_qr=True, budget_bytes=None)
    if arm in ("C0", "C1", "S1", "S2"):
        return SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", use_qr=True, budget_bytes=budget_bytes)
    if arm == "B0":
        return SubspaceCodecConfig(side_mode="adaptive", codec="int8", use_qr=True, budget_bytes=budget_bytes)
    if arm == "B1":
        return SubspaceCodecConfig(side_mode="adaptive", codec="int8", use_qr=False, budget_bytes=budget_bytes)
    raise ValueError(f"Unknown Stage 7 arm: {arm}")


def _encode_int4_left_variant(
    spectra: list[PCASpectrum],
    covs_f64: list[torch.Tensor] | None,
    arm: str,
    cfg: SubspaceCodecConfig,
) -> dict[str, Any]:
    """Encode C0/C1/S1/S2 under exact SC3B container contract with full-boundary encode timing."""
    from sc203_bplus.subspace_codec import quantize_pack_int4_columns

    t_total_0 = time.perf_counter()
    caps, alloc_ok = allocate_columns_for_budget(spectra, cfg)

    def _pack_once(cur_caps: list[int]) -> tuple[bytes, dict[str, Any], list[torch.Tensor], list[dict[str, Any]]]:
        scale_metas: list[dict[str, Any]] = []
        ordered: list[np.ndarray] = []
        true_bases: list[torch.Tensor] = []
        q_diags: list[dict[str, Any]] = []

        for s_idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(sp, cfg.side_mode, max_cols=cap, minor_strategy=cfg.minor_strategy)
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            arrays: dict[str, np.ndarray] = {"mu": mu_fp16}

            if m > 0:
                c_d = dct2_matrix(dim, dtype=torch.float32)
                if arm == "C0":
                    c_m = dct2_matrix(m, dtype=torch.float32)
                    v_mat = (c_d @ u_true) @ c_m.T
                    packed, sc = quantize_pack_int4_columns(v_mat)
                    q_diag: dict[str, Any] = {}
                elif arm == "C1":
                    v_mat = c_d @ u_true
                    packed, sc = quantize_pack_int4_columns(v_mat)
                    q_diag = {}
                elif arm == "S1":
                    v_mat = c_d @ u_true
                    packed, sc, q_diag = quantize_s1_mse_clip_columns(v_mat)
                elif arm == "S2":
                    if covs_f64 is None:
                        raise ValueError("S2 requires float64 build covariance matrices")
                    packed, sc, q_diag = quantize_s2_gptq_columns(u_true, covs_f64[s_idx], gamma=S2_GAMMA)
                else:
                    raise ValueError(f"Unsupported INT4 arm: {arm}")
            else:
                packed, sc = quantize_pack_int4_columns(u_true)
                q_diag = {}

            arrays["basis"] = packed
            arrays["scales"] = sc
            scale_metas.append({
                "dim": dim,
                "m": m,
                "full_m": full_m,
                "k_top": sp.k_top,
                "side": chosen_side,
                "codec": "int4_dct",  # Decoder contract unchanged (+0 byte!)
                "arrays": {
                    name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                    for name, arr in arrays.items()
                },
            })
            true_bases.append(u_true)
            q_diags.append(q_diag)
            for name in sorted(arrays.keys()):
                ordered.append(arrays[name])

        header = {
            "v": 1,
            "side_mode": cfg.side_mode,
            "codec": "int4_dct",
            "use_qr": cfg.use_qr,
            "minor_strategy": cfg.minor_strategy,
            "alloc": cfg.allocation_mode,
            "sw": list(cfg.scale_weights),
            "scales": scale_metas,
            "extra_arrays": {},
        }
        raw_bytes = serialize_class_bank(header, ordered)
        return raw_bytes, header, true_bases, q_diags

    raw_bytes, header, true_bases, q_diags = _pack_once(caps)
    feasible = alloc_ok
    if cfg.budget_bytes is not None and len(raw_bytes) > cfg.budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > cfg.budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header, true_bases, q_diags = _pack_once(cur_caps)
        feasible = len(raw_bytes) <= cfg.budget_bytes
    total_encode_ms = (time.perf_counter() - t_total_0) * 1000.0

    basis_only_bytes = sum(int(sm["arrays"]["basis"]["nbytes"]) for sm in header["scales"])
    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "basis_only_bytes": basis_only_bytes,
        "feasible": bool(feasible),
        "payload_sha256": sha256(raw_bytes).hexdigest(),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "encode_ms": float(total_encode_ms),
        "quant_diagnostics": q_diags,
    }


def encode_stage7_bank(
    spectra: list[PCASpectrum],
    covs_f64: list[torch.Tensor] | None,
    arm: str,
    budget_bytes: int | None,
) -> dict[str, Any]:
    """Encode a Stage 7 arm (`C0, C1, S1, S2, B0, B1, top_fp16_full`) at `budget_bytes`."""
    cfg = _codec_config_for_arm(arm, budget_bytes)
    if arm in ("C0", "C1", "S1", "S2"):
        out = _encode_int4_left_variant(spectra, covs_f64, arm, cfg)
        if arm == "C0":
            # Strictly verify bit-exact parity with locked encode_class_bank
            locked_enc = encode_class_bank(spectra, cfg)
            if out["payload"] != locked_enc["payload"]:
                raise AssertionError("Stage 7 C0 payload diverged from locked encode_class_bank")
        return out

    t0 = time.perf_counter()
    enc = encode_class_bank(spectra, cfg)
    encode_ms = (time.perf_counter() - t0) * 1000.0
    enc["encode_ms"] = float(encode_ms)
    enc["quant_diagnostics"] = [{} for _ in spectra]
    return enc


# ---------------------------------------------------------------------------
# Pre-QR Geometry & Post-QR Production Spectral-Energy Audit
# ---------------------------------------------------------------------------


def _reconstruct_pre_qr_basis_from_sc3b(sm: dict[str, Any], arrs: dict[str, np.ndarray]) -> torch.Tensor:
    dim = int(sm["dim"])
    m = int(sm["m"])
    codec = str(sm["codec"])
    if m == 0:
        return torch.zeros((dim, 0), dtype=torch.float32)
    cpu = torch.device("cpu")
    if codec == "fp16":
        return torch.as_tensor(arrs["basis"], device=cpu, dtype=torch.float32)
    if codec == "int8":
        return dequantize_int8_columns(arrs["basis"], arrs["scales"], cpu)
    if codec == "int4_raw":
        return unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, cpu)
    if codec == "int4_dct":
        v_hat = unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, cpu)
        c_d = dct2_matrix(dim, device=cpu, dtype=torch.float32)
        return c_d.T @ v_hat
    raise ValueError(f"Unsupported codec in SC3B audit: {codec}")


def audit_decoded_bank_geometry(
    payload: bytes,
    true_bases: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    device: torch.device,
    *,
    build_tokens: list[torch.Tensor] | None = None,
    build_mus_f64: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Decode SC3B through production `load_class_bank` and audit pre-QR W & post-QR Q."""
    header, scales_arrays, _ = deserialize_class_bank(payload)
    loaded = load_class_bank(payload, device, true_bases=true_bases, compute_diagnostics=True)
    use_qr = bool(header.get("use_qr", True))

    scale_audits: list[dict[str, Any]] = []
    for s_idx, (sm, arrs, head, diag) in enumerate(
        zip(header["scales"], scales_arrays, loaded["heads"], loaded["diagnostics"], strict=True)
    ):
        m = int(sm["m"])
        cov64 = covs_f64[s_idx].to(device=torch.device("cpu"), dtype=torch.float64)
        u_64 = true_bases[s_idx].detach().cpu().to(torch.float64)
        true_energy = float(torch.sum(u_64 * (cov64 @ u_64)).item())

        if m == 0:
            scale_audits.append({
                "scale_idx": s_idx,
                "m": 0,
                "sigma_min_W": 1.0,
                "sigma_max_W": 1.0,
                "cond2_W": 1.0,
                "min_abs_R_ii": 1.0 if use_qr else None,
                "orthonorm_fro_err": float(diag["orthonorm_fro_err"]),
                "sin_theta_max": float(diag["sin_theta_max"] or 0.0),
                "rank_deficient": bool(diag["rank_deficient"]),
                "true_basis_build_energy": true_energy,
                "post_qr_build_energy": 0.0,
                "post_qr_leak_delta": 0.0,
                "post_qr_energy_ratio": 1.0,
                "empirical_energy_check_diff": 0.0,
            })
            continue

        w_pre_qr = _reconstruct_pre_qr_basis_from_sc3b(sm, arrs)
        sv = torch.linalg.svdvals(w_pre_qr.to(torch.float64))
        sigma_min_w = float(sv.min().item())
        sigma_max_w = float(sv.max().item())
        cond2_w = sigma_max_w / max(sigma_min_w, 1e-12)

        min_abs_r_ii: float | None = None
        if use_qr:
            _, r_mat = torch.linalg.qr(w_pre_qr, mode="reduced")
            min_abs_r_ii = float(torch.diagonal(r_mat).abs().min().item())

        # Strictly use production Q returned by load_class_bank (cast only for trace)
        q_prod_64 = head["Q"].detach().cpu().to(torch.float64)
        post_qr_energy = float(torch.sum(q_prod_64 * (cov64 @ q_prod_64)).item())

        emp_diff: float | None = None
        if build_tokens is not None and build_mus_f64 is not None:
            flat_b = build_tokens[s_idx].reshape(-1, build_tokens[s_idx].shape[-1]).cpu().to(torch.float64)
            xc = flat_b - build_mus_f64[s_idx].cpu().to(torch.float64)
            emp_energy = float((xc @ q_prod_64).square().sum().item()) / float(max(flat_b.shape[0] - 1, 1))
            emp_diff = abs(post_qr_energy - emp_energy)

        scale_audits.append({
            "scale_idx": s_idx,
            "m": m,
            "sigma_min_W": sigma_min_w,
            "sigma_max_W": sigma_max_w,
            "cond2_W": cond2_w,
            "min_abs_R_ii": min_abs_r_ii,
            "orthonorm_fro_err": float(diag["orthonorm_fro_err"]),
            "sin_theta_max": float(diag["sin_theta_max"] or 0.0),
            "rank_deficient": bool(diag["rank_deficient"]),
            "true_basis_build_energy": true_energy,
            "post_qr_build_energy": post_qr_energy,
            "post_qr_leak_delta": post_qr_energy - true_energy,
            "post_qr_energy_ratio": post_qr_energy / max(true_energy, 1e-12),
            "empirical_energy_check_diff": emp_diff,
        })

    return {
        "loaded_bank": loaded,
        "scale_audits": scale_audits,
        "min_sigma_min_W": min(sa["sigma_min_W"] for sa in scale_audits),
        "max_cond2_W": max(sa["cond2_W"] for sa in scale_audits),
        "min_abs_R_ii": min((sa["min_abs_R_ii"] for sa in scale_audits if sa["min_abs_R_ii"] is not None), default=1.0),
        "max_orthonorm_err": max(sa["orthonorm_fro_err"] for sa in scale_audits),
        "max_sin_theta": max(sa["sin_theta_max"] for sa in scale_audits),
        "rank_deficient_any": any(sa["rank_deficient"] for sa in scale_audits),
        "mean_post_qr_energy_ratio": float(np.mean([sa["post_qr_energy_ratio"] for sa in scale_audits])),
    }


# ---------------------------------------------------------------------------
# Interleaved Cold-Load Latency Profiler (B0 vs B1)
# ---------------------------------------------------------------------------


def benchmark_bank_load_interleaved(
    payload_b0: bytes,
    payload_b1: bytes,
    device: torch.device,
    *,
    warmup: int = LATENCY_WARMUP,
    repeats: int = LATENCY_REPEATS,
) -> dict[str, Any]:
    """Measure fresh-bank load latency for B0 vs B1 from in-memory SC3B blobs (zero Drive I/O)."""
    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _one_load(blob: bytes) -> float:
        _sync()
        t0 = time.perf_counter()
        _ = load_class_bank(blob, device, compute_diagnostics=False)
        _sync()
        return (time.perf_counter() - t0) * 1000.0

    for _ in range(warmup):
        _one_load(payload_b0)
        _one_load(payload_b1)

    b0_times: list[float] = []
    b1_times: list[float] = []
    for rep in range(repeats):
        if rep % 2 == 0:
            b0_times.append(_one_load(payload_b0))
            b1_times.append(_one_load(payload_b1))
        else:
            b1_times.append(_one_load(payload_b1))
            b0_times.append(_one_load(payload_b0))

    b0_arr = np.asarray(b0_times, dtype=np.float64)
    b1_arr = np.asarray(b1_times, dtype=np.float64)
    b0_p50, b0_p95 = float(np.percentile(b0_arr, 50)), float(np.percentile(b0_arr, 95))
    b1_p50, b1_p95 = float(np.percentile(b1_arr, 50)), float(np.percentile(b1_arr, 95))
    p50_red = 100.0 * (b0_p50 - b1_p50) / max(b0_p50, 1e-12)
    p95_red = 100.0 * (b0_p95 - b1_p95) / max(b0_p95, 1e-12)
    return {
        "warmup": int(warmup),
        "repeats": int(repeats),
        "b0_p50_ms": b0_p50,
        "b0_p95_ms": b0_p95,
        "b1_p50_ms": b1_p50,
        "b1_p95_ms": b1_p95,
        "p50_reduction_pct": p50_red,
        "p95_reduction_pct": p95_red,
        "saved_per_100_imgs_ms_per_img": (b0_p50 - b1_p50) / 100.0,
        "b0_samples_ms": b0_times,
        "b1_samples_ms": b1_times,
    }


def benchmark_encode_c0_vs_c1_interleaved(
    spectra: list[PCASpectrum],
    budget_bytes: int | None,
    *,
    warmup: int = ENCODE_BENCH_WARMUP,
    repeats: int = ENCODE_BENCH_REPEATS,
) -> dict[str, Any]:
    """Measure order-unbiased C0 vs C1 bank encode latency over identical allocation+serialize boundaries."""
    cfg_c0 = _codec_config_for_arm("C0", budget_bytes)
    cfg_c1 = _codec_config_for_arm("C1", budget_bytes)

    def _one_encode(arm: str, cfg: SubspaceCodecConfig) -> float:
        res = _encode_int4_left_variant(spectra, None, arm, cfg)
        return float(res["encode_ms"])

    for _ in range(warmup):
        _one_encode("C0", cfg_c0)
        _one_encode("C1", cfg_c1)

    c0_times: list[float] = []
    c1_times: list[float] = []
    for rep in range(repeats):
        if rep % 2 == 0:
            c0_times.append(_one_encode("C0", cfg_c0))
            c1_times.append(_one_encode("C1", cfg_c1))
        else:
            c1_times.append(_one_encode("C1", cfg_c1))
            c0_times.append(_one_encode("C0", cfg_c0))

    c0_arr = np.asarray(c0_times, dtype=np.float64)
    c1_arr = np.asarray(c1_times, dtype=np.float64)
    c0_p50, c0_p95 = float(np.percentile(c0_arr, 50)), float(np.percentile(c0_arr, 95))
    c1_p50, c1_p95 = float(np.percentile(c1_arr, 50)), float(np.percentile(c1_arr, 95))
    p50_speedup = 100.0 * (c0_p50 - c1_p50) / max(c0_p50, 1e-12)
    p95_speedup = 100.0 * (c0_p95 - c1_p95) / max(c0_p95, 1e-12)
    return {
        "warmup": int(warmup),
        "repeats": int(repeats),
        "c0_p50_ms": c0_p50,
        "c0_p95_ms": c0_p95,
        "c1_p50_ms": c1_p50,
        "c1_p95_ms": c1_p95,
        "p50_speedup_pct": p50_speedup,
        "p95_speedup_pct": p95_speedup,
        "c0_samples_ms": c0_times,
        "c1_samples_ms": c1_times,
    }


# ---------------------------------------------------------------------------
# Deterministic Per-Category Bootstrap & Replicate-Aligned Aggregation
# ---------------------------------------------------------------------------


def seed_for_category(root_seed: int, dataset: str, category: str) -> int:
    digest = sha256(f"{root_seed}:{dataset}:{category}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _build_image_order_digest(
    image_ids: list[str] | None,
    labels: np.ndarray,
    valid_loc: np.ndarray,
    masks_shape: tuple[int, ...],
) -> str:
    if image_ids is not None:
        if len(image_ids) != int(labels.shape[0]):
            raise ValueError(f"image_ids length {len(image_ids)} != labels length {labels.shape[0]}")
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Duplicate image_ids detected in split")
    payload = {
        "image_ids": image_ids if image_ids is not None else list(range(int(labels.shape[0]))),
        "labels": [int(x) for x in np.asarray(labels, dtype=np.int64).tolist()],
        "valid_loc": [bool(x) for x in np.asarray(valid_loc, dtype=bool).tolist()],
        "masks_shape": list(masks_shape),
    }
    return stable_dict_hash(payload)


def compute_category_bootstrap_vectors(
    dataset: str,
    category: str,
    masks: np.ndarray,
    labels: np.ndarray,
    maps_by_tag: dict[str, np.ndarray],
    contrasts: list[dict[str, str]],
    *,
    valid_loc: np.ndarray | None = None,
    image_ids: list[str] | None = None,
    n_resamples: int = 10_000,
    fpr_cap: float = 0.05,
    n_bins: int = 512,
    root_seed: int = ROOT_SEED,
) -> dict[str, Any]:
    """Compute paired per-category bootstrap replicate vectors using exact metrics.py logic."""
    masks_b = np.asarray(masks, dtype=bool)
    labels_arr = np.asarray(labels, dtype=np.int64).ravel()
    if masks_b.shape[0] != labels_arr.shape[0]:
        raise ValueError(f"Mask/label count mismatch in {dataset}/{category}")

    computed_valid = ~((labels_arr == 1) & (~masks_b.reshape(len(labels_arr), -1).any(axis=1)))
    if valid_loc is not None:
        v_loc = np.asarray(valid_loc, dtype=bool).ravel()
        if v_loc.shape[0] != labels_arr.shape[0]:
            raise ValueError(f"valid_loc length mismatch in {dataset}/{category}")
        if not np.array_equal(v_loc, computed_valid):
            raise ValueError(f"Supplied valid_loc inconsistent with labels/masks in {dataset}/{category}")
    else:
        v_loc = computed_valid

    img_digest = _build_image_order_digest(image_ids, labels_arr, v_loc, masks_b.shape)

    masks_eval = masks_b[v_loc] if not v_loc.all() else masks_b
    n_imgs = int(masks_eval.shape[0])
    if n_imgs == 0:
        raise ValueError(f"No valid localization images in {dataset}/{category}")

    cat_seed = seed_for_category(root_seed, dataset, category)
    rng = np.random.default_rng(cat_seed)
    probs = np.full(n_imgs, 1.0 / float(n_imgs), dtype=np.float64)
    weights = rng.multinomial(n_imgs, probs, size=n_resamples).astype(np.float64)

    # Integrate once per tag on the identical resampled image multiplicity matrix
    aupro_by_tag: dict[str, np.ndarray] = {}
    for tag, raw_maps in maps_by_tag.items():
        maps_f32 = np.asarray(raw_maps, dtype=np.float32)
        if maps_f32.shape != masks_b.shape:
            raise ValueError(f"Map shape {maps_f32.shape} != masks shape {masks_b.shape} for {tag}")
        if not np.isfinite(maps_f32).all():
            raise ValueError(f"Non-finite anomaly map values for {dataset}/{category} tag={tag}")
        maps_eval = maps_f32[v_loc] if not v_loc.all() else maps_f32
        bg_c, tot_b, ov_r, rc = _fast_aupro_curve_per_image(masks_eval, maps_eval, fpr_cap=fpr_cap, n_bins=n_bins)
        aupro_by_tag[tag] = _integrate_pro_batch(bg_c, tot_b, ov_r, rc, weights, fpr_cap=fpr_cap)

    deltas: dict[str, np.ndarray] = {}
    per_cat_meta: dict[str, dict[str, Any]] = {}
    for c in contrasts:
        cname = c["name"]
        ta, tb = c["tag_a"], c["tag_b"]
        if ta not in aupro_by_tag or tb not in aupro_by_tag:
            continue
        delta_pp = 100.0 * (aupro_by_tag[ta] - aupro_by_tag[tb])
        deltas[cname] = delta_pp
        fin = delta_pp[np.isfinite(delta_pp)]
        per_cat_meta[cname] = {
            "n_finite": int(fin.size),
            "mean_pp": float(np.mean(fin)) if fin.size else float("nan"),
        }

    return {
        "dataset": dataset,
        "category": category,
        "cat_seed": int(cat_seed),
        "n_resamples": int(n_resamples),
        "n_valid_loc_images": n_imgs,
        "image_order_sha256": img_digest,
        "deltas": deltas,
        "per_cat_meta": per_cat_meta,
    }


def save_category_boot_npz(path: Path, deltas: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **{k: np.asarray(v, dtype=np.float64) for k, v in deltas.items()})
    digest = _file_sha256(tmp)
    tmp.replace(path)
    if _file_sha256(path) != digest:
        raise IOError(f"Bootstrap npz SHA-256 mismatch at {path}")
    return digest


def load_category_boot_npz(path: Path, expected_sha256: str) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing bootstrap vector file: {path}")
    actual = _file_sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"Corrupted bootstrap vector file {path}: {actual} != {expected_sha256}")
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=np.float64) for k in z.files}


def aggregate_dev27_bootstrap(
    boot_records: list[dict[str, Any]],
    contrasts: list[dict[str, str]],
    *,
    mvtec_cats: tuple[str, ...] = DATASET_SOURCES["mvtec_ad"]["categories"],
    visa_cats: tuple[str, ...] = DATASET_SOURCES["visa"]["categories"],
) -> dict[str, dict[str, Any]]:
    """Replicate-aligned 0.5*MVTec + 0.5*VisA bootstrap aggregation (never filtering NaNs before pairing)."""
    by_ds_cat = {(r["dataset"], r["category"]): r for r in boot_records}
    for ds, cats in (("mvtec_ad", mvtec_cats), ("visa", visa_cats)):
        missing = [c for c in cats if (ds, c) not in by_ds_cat]
        if missing:
            raise ValueError(f"Missing Dev-27 categories for {ds}: {missing}")

    n_resamples_set = {int(r["n_resamples"]) for r in boot_records}
    if len(n_resamples_set) != 1:
        raise ValueError(f"Inconsistent n_resamples across categories: {n_resamples_set}")
    n_resamples = next(iter(n_resamples_set))

    out: dict[str, dict[str, Any]] = {}
    for c in contrasts:
        cname = c["name"]
        mv_stack = np.stack([by_ds_cat[("mvtec_ad", cat)]["deltas"][cname] for cat in mvtec_cats], axis=0)
        vi_stack = np.stack([by_ds_cat[("visa", cat)]["deltas"][cname] for cat in visa_cats], axis=0)

        # Keep exact replicate alignment; do NOT use nanmean across categories or filter independently
        mv_rep = np.mean(mv_stack, axis=0)
        vi_rep = np.mean(vi_stack, axis=0)
        dev_rep = 0.5 * (mv_rep + vi_rep)

        mv_fin = mv_rep[np.isfinite(mv_rep)]
        vi_fin = vi_rep[np.isfinite(vi_rep)]
        dev_fin = dev_rep[np.isfinite(dev_rep)]
        if dev_fin.size == 0:
            raise ValueError(f"Zero finite bootstrap replicates for contrast {cname}")

        ci95_lo, ci95_hi = float(np.percentile(dev_fin, 2.5)), float(np.percentile(dev_fin, 97.5))
        bonf_lo, bonf_hi = float(np.percentile(dev_fin, 1.25)), float(np.percentile(dev_fin, 98.75))

        out[cname] = {
            "contrast": cname,
            "tag_a": c["tag_a"],
            "tag_b": c["tag_b"],
            "family": c["family"],
            "budget": c["budget"],
            "n_resamples": int(n_resamples),
            "n_finite_replicates": int(dev_fin.size),
            "mvtec_n_finite": int(mv_fin.size),
            "visa_n_finite": int(vi_fin.size),
            "boot_mean_pp": float(np.mean(dev_fin)),
            "ci95_low_pp": ci95_lo,
            "ci95_high_pp": ci95_hi,
            "bonf975_low_pp": bonf_lo,
            "bonf975_high_pp": bonf_hi,
            "mvtec_boot_mean_pp": float(np.mean(mv_fin)),
            "mvtec_ci95": [float(np.percentile(mv_fin, 2.5)), float(np.percentile(mv_fin, 97.5))],
            "visa_boot_mean_pp": float(np.mean(vi_fin)),
            "visa_ci95": [float(np.percentile(vi_fin, 2.5)), float(np.percentile(vi_fin, 97.5))],
        }
    return out


# ---------------------------------------------------------------------------
# Decision Engine & Stage 7 Lock V2 Manifest
# ---------------------------------------------------------------------------


def _macro_mean(rows: list[dict[str, Any]], arm: str, budget: str, metric_key: str) -> tuple[float, float, float]:
    sub = [r for r in rows if r["arm"] == arm and r["budget"] == budget]
    mv_vals = [float(r[metric_key]) for r in sub if r["dataset"] == "mvtec_ad" and r.get(metric_key) is not None]
    vi_vals = [float(r[metric_key]) for r in sub if r["dataset"] == "visa" and r.get(metric_key) is not None]
    if not mv_vals or not vi_vals:
        raise ValueError(f"Missing dataset rows for arm={arm}, budget={budget}, metric={metric_key}")
    mv_mean = float(np.mean(mv_vals))
    vi_mean = float(np.mean(vi_vals))
    return mv_mean, vi_mean, 0.5 * (mv_mean + vi_mean)


def evaluate_stage7_decision(
    per_cat_rows: list[dict[str, Any]],
    boot_summary: dict[str, dict[str, Any]],
    *,
    encode_speedup_c1_p50_pct: float | None = None,
) -> dict[str, Any]:
    """Evaluate all V3.1 gates and tie-breaker using unrounded means & aggregated CIs."""
    candidates_eval: dict[str, dict[str, Any]] = {}

    for arm in ("S1", "S2"):
        _, _, arm_64 = _macro_mean(per_cat_rows, arm, "64k", "aupro_05_pct")
        mv_arm_64, vi_arm_64, _ = _macro_mean(per_cat_rows, arm, "64k", "aupro_05_pct")
        mv_c0_64, vi_c0_64, c0_64 = _macro_mean(per_cat_rows, "C0", "64k", "aupro_05_pct")

        _, _, arm_128 = _macro_mean(per_cat_rows, arm, "128k", "aupro_05_pct")
        _, _, c0_128 = _macro_mean(per_cat_rows, "C0", "128k", "aupro_05_pct")

        _, _, arm_full = _macro_mean(per_cat_rows, arm, "full", "aupro_05_pct")
        _, _, fp16_full = _macro_mean(per_cat_rows, "top_fp16_full", "full", "aupro_05_pct")

        _, _, arm_sp5_64 = _macro_mean(per_cat_rows, arm, "64k", "small_aupro_05_pct")
        _, _, c0_sp5_64 = _macro_mean(per_cat_rows, "C0", "64k", "small_aupro_05_pct")

        _, _, arm_ap_64 = _macro_mean(per_cat_rows, arm, "64k", "pixel_ap_pct")
        _, _, c0_ap_64 = _macro_mean(per_cat_rows, "C0", "64k", "pixel_ap_pct")

        arm_rows = [r for r in per_cat_rows if r["arm"] == arm]
        min_sigma = min(float(r["min_sigma_min_W"]) for r in arm_rows)
        any_rank_def = any(bool(r["rank_deficient_any"]) for r in arm_rows)
        all_finite = all(bool(r.get("all_finite", True)) for r in arm_rows)
        zero_byte_all = all(bool(r["zero_byte_vs_c1"]) for r in arm_rows)
        all_under_cap = all(bool(r["feasible"]) for r in arm_rows)

        boot_64 = boot_summary[f"PROMOTE_64k_{arm}_vs_C0"]
        boot_full_c0 = boot_summary[f"GUARD_full_{arm}_vs_C0"]
        boot_full_fp16 = boot_summary[f"FULL_{arm}_vs_top_fp16_full"]

        delta_64k_vs_c0 = arm_64 - c0_64
        mv_delta_64k = mv_arm_64 - mv_c0_64
        vi_delta_64k = vi_arm_64 - vi_c0_64
        delta_128k_vs_c0 = arm_128 - c0_128
        full_vs_fp16_obs = arm_full - fp16_full
        sp5_drop_64 = c0_sp5_64 - arm_sp5_64
        ap_drop_64 = c0_ap_64 - arm_ap_64

        gates = {
            "delta_64k_vs_c0_ge_030": delta_64k_vs_c0 >= PROMOTE_DELTA_64K_PP,
            "bonf975_low_64k_vs_c0_gt_0": float(boot_64["bonf975_low_pp"]) > 0.0,
            "mvtec_64k_vs_c0_ge_neg020": mv_delta_64k >= DATASET_MIN_DELTA_64K_PP,
            "visa_64k_vs_c0_ge_neg020": vi_delta_64k >= DATASET_MIN_DELTA_64K_PP,
            "delta_128k_vs_c0_ge_neg010": delta_128k_vs_c0 >= BUDGET_128K_MIN_DELTA_PP,
            "full_vs_c0_ci95_low_ge_neg010": float(boot_full_c0["ci95_low_pp"]) >= FULL_VS_C0_CI_LOW_MIN_PP,
            "full_vs_fp16_obs_ge_neg050": full_vs_fp16_obs >= FULL_VS_FP16_OBS_MIN_PP,
            "sp5_q25_drop_64k_le_030": sp5_drop_64 <= MAX_SECONDARY_DROP_PP,
            "pixel_ap_drop_64k_le_030": ap_drop_64 <= MAX_SECONDARY_DROP_PP,
            "min_sigma_min_W_ge_050": min_sigma >= SIGMA_MIN_GATE,
            "no_rank_deficiency": not any_rank_def,
            "all_finite": all_finite,
            "zero_byte_overhead_all": zero_byte_all,
            "all_under_cap": all_under_cap,
        }
        passed_all = all(gates.values())
        fp16_equiv_label = (
            float(boot_full_fp16["ci95_low_pp"]) >= -EQUIV_MARGIN_PP
            and float(boot_full_fp16["ci95_high_pp"]) <= EQUIV_MARGIN_PP
        )
        candidates_eval[arm] = {
            "passed_all_gates": passed_all,
            "gates": gates,
            "metrics": {
                "obs_aupro_64k_dev": arm_64,
                "c0_aupro_64k_dev": c0_64,
                "delta_64k_vs_c0_pp": delta_64k_vs_c0,
                "bonf975_ci_64k_vs_c0_pp": [float(boot_64["bonf975_low_pp"]), float(boot_64["bonf975_high_pp"])],
                "mvtec_delta_64k_vs_c0_pp": mv_delta_64k,
                "visa_delta_64k_vs_c0_pp": vi_delta_64k,
                "delta_128k_vs_c0_pp": delta_128k_vs_c0,
                "full_vs_c0_ci95_pp": [float(boot_full_c0["ci95_low_pp"]), float(boot_full_c0["ci95_high_pp"])],
                "full_vs_fp16_obs_pp": full_vs_fp16_obs,
                "full_vs_fp16_ci95_pp": [float(boot_full_fp16["ci95_low_pp"]), float(boot_full_fp16["ci95_high_pp"])],
                "full_vs_fp16_equivalent_label": fp16_equiv_label,
                "sp5_q25_drop_64k_pp": sp5_drop_64,
                "pixel_ap_drop_64k_pp": ap_drop_64,
                "min_sigma_min_W": min_sigma,
            },
        }

    # Evaluate C1 simplification gate across ALL THREE budgets (64k, 128k, full)
    c1_sp5_drops: dict[str, float] = {}
    c1_ap_drops: dict[str, float] = {}
    for b_lbl, _ in BUDGET_SPECS:
        _, _, c1_sp5_b = _macro_mean(per_cat_rows, "C1", b_lbl, "small_aupro_05_pct")
        _, _, c0_sp5_b = _macro_mean(per_cat_rows, "C0", b_lbl, "small_aupro_05_pct")
        _, _, c1_ap_b = _macro_mean(per_cat_rows, "C1", b_lbl, "pixel_ap_pct")
        _, _, c0_ap_b = _macro_mean(per_cat_rows, "C0", b_lbl, "pixel_ap_pct")
        c1_sp5_drops[b_lbl] = c0_sp5_b - c1_sp5_b
        c1_ap_drops[b_lbl] = c0_ap_b - c1_ap_b

    c1_equiv_all = all(
        float(boot_summary[f"TECH_{b}_C1_vs_C0"]["ci95_low_pp"]) >= -EQUIV_MARGIN_PP
        and float(boot_summary[f"TECH_{b}_C1_vs_C0"]["ci95_high_pp"]) <= EQUIV_MARGIN_PP
        for b, _ in BUDGET_SPECS
    )
    c1_sp5_all_ok = all(drop <= MAX_SECONDARY_DROP_PP for drop in c1_sp5_drops.values())
    c1_ap_all_ok = all(drop <= MAX_SECONDARY_DROP_PP for drop in c1_ap_drops.values())
    c1_speed_ok = (encode_speedup_c1_p50_pct is not None) and (encode_speedup_c1_p50_pct >= C1_ENCODE_SPEEDUP_MIN_PCT)
    c1_eval = {
        "ci95_within_050pp_all_budgets": c1_equiv_all,
        "sp5_q25_drops_by_budget_pp": c1_sp5_drops,
        "pixel_ap_drops_by_budget_pp": c1_ap_drops,
        "sp5_q25_drop_64k_le_030": c1_sp5_drops["64k"] <= MAX_SECONDARY_DROP_PP,
        "pixel_ap_drop_64k_le_030": c1_ap_drops["64k"] <= MAX_SECONDARY_DROP_PP,
        "sp5_q25_drop_all_budgets_le_030": c1_sp5_all_ok,
        "pixel_ap_drop_all_budgets_le_030": c1_ap_all_ok,
        "encode_p50_speedup_pct": encode_speedup_c1_p50_pct,
        "encode_p50_speedup_ge_10pct": c1_speed_ok,
    }
    c1_eval["passed_simplification"] = all([
        c1_eval["ci95_within_050pp_all_budgets"],
        c1_eval["sp5_q25_drop_all_budgets_le_030"],
        c1_eval["pixel_ap_drop_all_budgets_le_030"],
        c1_eval["encode_p50_speedup_ge_10pct"],
    ])

    s1_pass = candidates_eval["S1"]["passed_all_gates"]
    s2_pass = candidates_eval["S2"]["passed_all_gates"]
    s2_minus_s1_64 = (
        candidates_eval["S2"]["metrics"]["obs_aupro_64k_dev"]
        - candidates_eval["S1"]["metrics"]["obs_aupro_64k_dev"]
    )
    h2h_64 = boot_summary["HEAD2HEAD_64k_S2_vs_S1"]

    if s1_pass and s2_pass:
        selected_arm = "S2" if s2_minus_s1_64 >= TIEBREAK_S2_MINUS_S1_PP else "S1"
        status = f"promoted_{selected_arm}"
        reason = (
            f"Both S1 and S2 passed all V3.1 gates; S2 - S1 @64k = {s2_minus_s1_64:+.4f} pp "
            f"(tie-breaker threshold {TIEBREAK_S2_MINUS_S1_PP:+.2f} pp) -> selected {selected_arm}."
        )
    elif s2_pass:
        selected_arm = "S2"
        status = "promoted_S2"
        reason = "Only S2 passed all V3.1 promotion gates."
    elif s1_pass:
        selected_arm = "S1"
        status = "promoted_S1"
        reason = "Only S1 passed all V3.1 promotion gates."
    else:
        selected_arm = "C0"
        status = "fallback_lock_v1"
        reason = "Neither S1 nor S2 passed all V3.1 promotion gates; retaining Stage 4 lock v1 (C0)."

    return {
        "protocol_version": PROTOCOL_V31_VERSION,
        "status": status,
        "selected_arm": selected_arm,
        "bplus_locked_arm": "B0",
        "reason": reason,
        "s2_minus_s1_64k_obs_pp": s2_minus_s1_64,
        "s2_minus_s1_64k_boot": {
            "boot_mean_pp": h2h_64["boot_mean_pp"],
            "ci95_low_pp": h2h_64["ci95_low_pp"],
            "ci95_high_pp": h2h_64["ci95_high_pp"],
        },
        "candidates": candidates_eval,
        "c1_simplification": c1_eval,
    }


def compute_manifest_self_hash(doc: dict[str, Any]) -> str:
    """Canonical SHA-256 of Stage 7 lock manifest excluding `manifest_sha256`."""
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    return stable_dict_hash(body)


def compute_manifest_semantic_hash(doc: dict[str, Any]) -> str:
    """Canonical SHA-256 excluding volatile timestamp and self-hash to detect conflicting re-locks."""
    body = {k: v for k, v in doc.items() if k not in ("manifest_sha256", "frozen_at_utc")}
    return stable_dict_hash(body)


def verify_stage7_manifest_file(manifest_path: Path) -> dict[str, Any]:
    """Load `stage7_lock_v2_manifest.json` and verify canonical self-hash + optional `.sha256` sidecar."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage 7 manifest not found: {manifest_path}")
    sidecar = manifest_path.with_suffix(".json.sha256")
    raw_sha = _file_sha256(manifest_path)
    if sidecar.is_file():
        recorded_raw_sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if recorded_raw_sha != raw_sha:
            raise RuntimeError(
                f"Manifest file SHA-256 mismatch vs sidecar {sidecar}: {raw_sha} != {recorded_raw_sha}"
            )
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared_self = doc.get("manifest_sha256")
    expected_self = compute_manifest_self_hash(doc)
    if not declared_self or declared_self != expected_self:
        raise RuntimeError(
            f"Manifest self-hash mismatch in {manifest_path}: declared={declared_self}, computed={expected_self}"
        )
    return doc


def build_stage7_manifest_doc(
    decision: dict[str, Any],
    core_verification: dict[str, Any],
    runner_sha256: str,
    *,
    stage1_parity: dict[str, Any] | None = None,
    pilot_gate: dict[str, Any] | None = None,
    runtime_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sel = decision["selected_arm"]
    doc: dict[str, Any] = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_V31_VERSION,
        "status": decision["status"],
        "selected_v3_arm": sel,
        "bplus_arm": "B0",
        "runtime_fingerprint": runtime_fingerprint,
        "locked_encoder_spec": {
            "arm": sel,
            "sc3b_codec_header": "int4_dct",
            "s1_alphas": list(S1_ALPHA_GRID) if sel == "S1" else None,
            "s2_gamma": S2_GAMMA if sel == "S2" else None,
            "s2_actorder": True if sel == "S2" else None,
            "s2_blocksize": 1 if sel == "S2" else None,
            "use_qr": True,
        },
        "decision_summary": decision,
        "stage1_parity": stage1_parity,
        "pilot_gate": pilot_gate,
        "stage4_core_verification": core_verification,
        "stage7_runner_sha256": runner_sha256,
    }
    doc["manifest_sha256"] = compute_manifest_self_hash(doc)
    return doc


# ---------------------------------------------------------------------------
# Lazy Feature Extraction & Per-Category Runner
# ---------------------------------------------------------------------------


def _load_encoder_lazy(device: torch.device):
    from sc203_bplus.features import load_dinov2_encoder

    return load_dinov2_encoder("b14", device, max_block=8)


def _extract_tokens_lazy(paths: list[Path], encoder, device: torch.device, pp: str, memmap_dir: Path) -> dict[str, torch.Tensor]:
    from sc203_bplus.features import extract_single_pass_features

    return extract_single_pass_features(
        paths,
        encoder,
        device,
        pp,
        batch_size=4,
        include_v1_v2=False,
        memmap_dir=memmap_dir,
    )


def _process_category_dev(
    dataset: str,
    category: str,
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    encoder,
    device: torch.device,
    ckpt: AtomicDriveCheckpoint,
    contrasts: list[dict[str, str]],
    *,
    runtime_fp: dict[str, Any] | None = None,
    n_bootstrap: int = 10_000,
    run_emp_energy_check: bool = False,
) -> dict[str, Any]:
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    manifest_file = manifests_dir / dataset / f"{category}.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Missing locked Dev split manifest: {manifest_file}")
    split_manifest_sha = _file_sha256(manifest_file)
    runner_sha = _file_sha256(Path(__file__).resolve())
    rt_fp = runtime_fp if runtime_fp is not None else get_runtime_fingerprint(device)

    unit_id = f"stage7_dev/{dataset}__{category}"
    key_spec = {
        "protocol": PROTOCOL_V31_VERSION,
        "runner_sha256": runner_sha,
        "runtime_fingerprint_sha256": rt_fp["fingerprint_sha256"],
        "split_manifest_sha256": split_manifest_sha,
        "ds": dataset,
        "cat": category,
        "pp": pp,
        "mask_geom": expected_mask_geometry(dataset),
        "root_seed": ROOT_SEED,
        "n_bootstrap": int(n_bootstrap),
        "gamma": S2_GAMMA,
        "s1_alphas": list(S1_ALPHA_GRID),
    }
    boot_npz_path = out_dir / "checkpoints" / "boot" / f"{dataset}__{category}.npz"

    cached = ckpt.load(unit_id, key_spec)
    if cached is not None and boot_npz_path.is_file():
        boot_sha = cached["boot_npz_sha256"]
        deltas = load_category_boot_npz(boot_npz_path, boot_sha)
        cached["boot_record"]["deltas"] = deltas
        print(f"[SKIP DONE] {dataset}/{category}", flush=True)
        return cached

    t0 = time.perf_counter()
    sp_data = load_locked_manifest_split(manifest_file, datasets_dir / dataset, preprocessing=pp)
    build_paths = sp_data["splits"]["build"]["paths"]
    test_paths = sp_data["splits"]["test"]["paths"]
    test_ids = sp_data["splits"]["test"].get("ids") or [p.relative_to(datasets_dir / dataset).as_posix() for p in test_paths]
    labels = sp_data["labels"]
    masks = sp_data["masks"]
    valid_loc = sp_data["valid_loc"]

    tmp_mm = _stage7_tmp_dir("tmp_stage7_mm", f"{dataset}__{category}")
    if tmp_mm.exists():
        shutil.rmtree(tmp_mm, ignore_errors=True)
    tmp_mm.mkdir(parents=True, exist_ok=True)

    print(f"\n>>> [STAGE 7] {dataset}/{category} (build={len(build_paths)}, test={len(test_paths)})", flush=True)
    bf = _extract_tokens_lazy(build_paths, encoder, device, pp, tmp_mm / "build")
    tf = _extract_tokens_lazy(test_paths, encoder, device, pp, tmp_mm / "test")
    b_toks = [bf["sub_392"], bf["sub_784"]]
    t_toks = [tf["sub_392"], tf["sub_784"]]

    spectra = [fit_pca_spectrum(b_toks[0], device=device), fit_pca_spectrum(b_toks[1], device=device)]
    mus_f64: list[torch.Tensor] = []
    covs_f64: list[torch.Tensor] = []
    for s in range(2):
        mu64, cov64 = compute_build_cov_f64(b_toks[s], device=device)
        mus_f64.append(mu64)
        covs_f64.append(cov64)

    ev224 = ExtendedLocalization(masks[valid_loc] if not valid_loc.all() else masks).on_device(device)

    per_cat_rows: list[dict[str, Any]] = []
    maps_by_tag: dict[str, np.ndarray] = {}
    c1_bytes_by_budget: dict[str, int] = {}
    b0_payloads: dict[str, bytes] = {}
    b1_payloads: dict[str, bytes] = {}

    # Encode C1 first per budget so we can enforce exact len(SC3B_arm) == len(SC3B_C1)
    eval_order = ("top_fp16_full", "C1", "C0", "S1", "S2", "B0", "B1")
    for arm in eval_order:
        for b_lbl, b_bytes in _arm_budgets(arm):
            tag = _tag_name(arm, b_lbl)
            enc = encode_stage7_bank(spectra, covs_f64, arm, b_bytes)
            if arm == "C1":
                c1_bytes_by_budget[b_lbl] = int(enc["raw_bytes"])
            if arm == "B0":
                b0_payloads[b_lbl] = enc["payload"]
            elif arm == "B1":
                b1_payloads[b_lbl] = enc["payload"]

            audit = audit_decoded_bank_geometry(
                enc["payload"],
                enc["true_bases"],
                covs_f64,
                device,
                build_tokens=b_toks if run_emp_energy_check else None,
                build_mus_f64=mus_f64 if run_emp_energy_check else None,
            )
            ld = audit["loaded_bank"]
            scores, maps = score_multiscale_bank(t_toks, ld, device)
            met = evaluate_predictions(labels, masks, scores, maps, device, evaluator=ev224)

            maps_np = maps.detach().cpu().numpy().astype(np.float32)
            all_finite = bool(np.isfinite(maps_np).all())
            maps_by_tag[tag] = maps_np

            zero_byte_vs_c1 = (
                int(enc["raw_bytes"]) == c1_bytes_by_budget[b_lbl]
                if arm in ("C0", "C1", "S1", "S2")
                else True
            )
            q_diags = enc.get("quant_diagnostics", [{}, {}])
            overflow_mean = float(np.mean([d.get("overflow_rate", 0.0) for d in q_diags]))
            boundary_mean = float(np.mean([d.get("boundary_rate", 0.0) for d in q_diags]))
            mean_alpha = float(np.mean([d.get("mean_alpha", 1.0) for d in q_diags]))
            emp_diffs = [sa["empirical_energy_check_diff"] for sa in audit["scale_audits"] if sa["empirical_energy_check_diff"] is not None]

            per_cat_rows.append({
                "dataset": dataset,
                "category": category,
                "arm": arm,
                "budget": b_lbl,
                "tag": tag,
                "budget_bytes": b_bytes if b_bytes is not None else -1,
                "feasible": bool(enc["feasible"]),
                "raw_bytes": int(enc["raw_bytes"]),
                "raw_kib": float(enc["raw_bytes"]) / 1024.0,
                "zero_byte_vs_c1": bool(zero_byte_vs_c1),
                "cols_392": int(enc["cols_per_scale"][0]),
                "cols_784": int(enc["cols_per_scale"][1]),
                "full_392": int(enc["full_ranks"][0]),
                "full_784": int(enc["full_ranks"][1]),
                "side_392": str(enc["sides_per_scale"][0]),
                "side_784": str(enc["sides_per_scale"][1]),
                "encode_ms": float(enc["encode_ms"]),
                "load_ms": float(ld["load_ms"]),
                "min_sigma_min_W": float(audit["min_sigma_min_W"]),
                "max_cond2_W": float(audit["max_cond2_W"]),
                "min_abs_R_ii": float(audit["min_abs_R_ii"]),
                "max_orthonorm_err": float(audit["max_orthonorm_err"]),
                "max_sin_theta": float(audit["max_sin_theta"]),
                "rank_deficient_any": bool(audit["rank_deficient_any"]),
                "true_energy_392": float(audit["scale_audits"][0]["true_basis_build_energy"]),
                "true_energy_784": float(audit["scale_audits"][1]["true_basis_build_energy"]),
                "post_qr_energy_392": float(audit["scale_audits"][0]["post_qr_build_energy"]),
                "post_qr_energy_784": float(audit["scale_audits"][1]["post_qr_build_energy"]),
                "mean_post_qr_energy_ratio": float(audit["mean_post_qr_energy_ratio"]),
                "max_post_qr_energy_ratio": float(max(sa["post_qr_energy_ratio"] for sa in audit["scale_audits"])),
                "max_emp_energy_diff": max(emp_diffs) if emp_diffs else None,
                "s2_overflow_rate": overflow_mean,
                "s2_boundary_rate": boundary_mean,
                "s1_mean_alpha": mean_alpha,
                "all_finite": all_finite,
                "aupro_05_pct": 100.0 * float(met["aupro_05"]),
                "aupro_30_pct": 100.0 * float(met["aupro_30"]),
                "small_aupro_05_pct": (100.0 * float(met["small_aupro_05"])) if met.get("small_aupro_05") is not None else None,
                "pixel_ap_pct": 100.0 * float(met["pixel_ap"]),
                "image_auroc_pct": (100.0 * float(met["image_auroc"])) if met.get("image_auroc") is not None else None,
            })

    latency_rows: list[dict[str, Any]] = []
    encode_latency_rows: list[dict[str, Any]] = []
    for b_lbl, b_bytes in BUDGET_SPECS:
        lat = benchmark_bank_load_interleaved(b0_payloads[b_lbl], b1_payloads[b_lbl], device)
        latency_rows.append({
            "dataset": dataset,
            "category": category,
            "budget": b_lbl,
            "warmup": lat["warmup"],
            "repeats": lat["repeats"],
            "b0_p50_ms": lat["b0_p50_ms"],
            "b0_p95_ms": lat["b0_p95_ms"],
            "b1_p50_ms": lat["b1_p50_ms"],
            "b1_p95_ms": lat["b1_p95_ms"],
            "p50_reduction_pct": lat["p50_reduction_pct"],
            "p95_reduction_pct": lat["p95_reduction_pct"],
            "saved_per_100_imgs_ms_per_img": lat["saved_per_100_imgs_ms_per_img"],
        })
        enc_lat = benchmark_encode_c0_vs_c1_interleaved(spectra, b_bytes)
        encode_latency_rows.append({
            "dataset": dataset,
            "category": category,
            "budget": b_lbl,
            "warmup": enc_lat["warmup"],
            "repeats": enc_lat["repeats"],
            "c0_p50_ms": enc_lat["c0_p50_ms"],
            "c0_p95_ms": enc_lat["c0_p95_ms"],
            "c1_p50_ms": enc_lat["c1_p50_ms"],
            "c1_p95_ms": enc_lat["c1_p95_ms"],
            "p50_speedup_pct": enc_lat["p50_speedup_pct"],
            "p95_speedup_pct": enc_lat["p95_speedup_pct"],
        })

    boot_res = compute_category_bootstrap_vectors(
        dataset,
        category,
        masks,
        labels,
        maps_by_tag,
        contrasts,
        valid_loc=valid_loc,
        image_ids=test_ids,
        n_resamples=n_bootstrap,
    )
    boot_sha = save_category_boot_npz(boot_npz_path, boot_res["deltas"])

    # Free all anomaly maps immediately after saving replicate vectors
    del maps_by_tag, bf, tf, b_toks, t_toks, ev224, b0_payloads, b1_payloads
    shutil.rmtree(tmp_mm, ignore_errors=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    boot_record_meta = {
        "dataset": dataset,
        "category": category,
        "cat_seed": boot_res["cat_seed"],
        "n_resamples": boot_res["n_resamples"],
        "n_valid_loc_images": boot_res["n_valid_loc_images"],
        "image_order_sha256": boot_res["image_order_sha256"],
        "per_cat_meta": boot_res["per_cat_meta"],
    }
    payload_to_save = {
        "dataset": dataset,
        "category": category,
        "split_manifest_sha256": split_manifest_sha,
        "runner_sha256": runner_sha,
        "runtime_fingerprint": rt_fp,
        "total_sec": time.perf_counter() - t0,
        "per_cat_rows": per_cat_rows,
        "latency_rows": latency_rows,
        "encode_latency_rows": encode_latency_rows,
        "boot_npz_sha256": boot_sha,
        "boot_record": boot_record_meta,
    }
    ckpt.save(unit_id, key_spec, payload_to_save)

    out_payload = dict(payload_to_save)
    out_payload["boot_record"] = dict(boot_record_meta, deltas=boot_res["deltas"])
    print(f"    [SAVED & VERIFIED] {dataset}/{category} in {payload_to_save['total_sec']:.1f}s", flush=True)
    return out_payload


# ---------------------------------------------------------------------------
# Stage 1 Parity Check & Report Generation
# ---------------------------------------------------------------------------


def _codec_spec_for_arm(arm: str) -> tuple[str, str, bool]:
    if arm == "top_fp16_full":
        return "top", "fp16", True
    if arm in ("C0", "C1", "S1", "S2"):
        return "adaptive", "int4_dct", True
    if arm == "B0":
        return "adaptive", "int8", True
    if arm == "B1":
        return "adaptive", "int8", False
    raise ValueError(f"Unknown Stage 7 arm: {arm}")


def run_stage7_parity_check(
    drive_out: Path,
    per_cat_rows: list[dict[str, Any]],
    *,
    runtime_fp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Stage 7 C0, B0, and top_fp16_full against locked Stage 1 L4 CSVs (`exact_same_gpu`)."""
    rt_fp = runtime_fp if runtime_fp is not None else get_runtime_fingerprint()
    gpu_tier = str(rt_fp.get("gpu_tier", "OTHER"))
    parity_mode = "exact_same_gpu"

    h4_csv = resolve_unique_artifact(drive_out, "stage1_h4_codecs.csv", ("stage1_h4_codecs.csv", "03_results/stage1_dev_h1_h2_h4/stage1_h4_codecs.csv"))
    h12_csv = resolve_unique_artifact(drive_out, "stage1_h1_h2.csv", ("stage1_h1_h2.csv", "03_results/stage1_dev_h1_h2_h4/stage1_h1_h2.csv"))
    results_dir_present = (drive_out / "03_results").is_dir()
    if h4_csv is None and h12_csv is None:
        if results_dir_present:
            return {
                "checked": True,
                "mode": parity_mode,
                "gpu_name": rt_fp.get("gpu_name"),
                "status": "failed",
                "passed": False,
                "reason": f"03_results exists under {drive_out}, but neither stage1_h4_codecs.csv nor stage1_h1_h2.csv was found",
            }
        return {
            "checked": False,
            "mode": parity_mode,
            "gpu_name": rt_fp.get("gpu_name"),
            "status": "unavailable",
            "passed": None,
            "reason": "No stage1_h4_codecs.csv or stage1_h1_h2.csv found",
        }
    if results_dir_present and (h4_csv is None or h12_csv is None):
        return {
            "checked": True,
            "mode": parity_mode,
            "gpu_name": rt_fp.get("gpu_name"),
            "status": "failed",
            "passed": False,
            "h4_csv": str(h4_csv) if h4_csv else None,
            "h12_csv": str(h12_csv) if h12_csv else None,
            "reason": "Incomplete Stage 1 reference CSVs under 03_results (both stage1_h4_codecs.csv and stage1_h1_h2.csv required)",
        }

    locked: dict[tuple[str, str, str], dict[str, Any]] = {}
    for csv_p in (h4_csv, h12_csv):
        if csv_p is None or not csv_p.is_file():
            continue
        with csv_p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                locked[(row["dataset"], row["category"], row["tag"])] = {
                    "raw_bytes": int(float(row["raw_bytes"])),
                    "aupro_05_pct": float(row["aupro_05_pct"]),
                    "cols_392": int(float(row["cols_392"])) if "cols_392" in row and row["cols_392"] != "" else None,
                    "cols_784": int(float(row["cols_784"])) if "cols_784" in row and row["cols_784"] != "" else None,
                    "full_392": int(float(row["full_392"])) if "full_392" in row and row["full_392"] != "" else None,
                    "full_784": int(float(row["full_784"])) if "full_784" in row and row["full_784"] != "" else None,
                    "side_392": str(row.get("side_392", "")),
                    "side_784": str(row.get("side_784", "")),
                }

    h4_tags = {
        ("C0", "full"): "adaptive_int4_dct_full",
        ("C0", "128k"): "adaptive_int4_dct_128k",
        ("C0", "64k"): "adaptive_int4_dct_64k",
    }
    h12_tags = {
        ("top_fp16_full", "full"): "top_fp16_full",
        ("B0", "full"): "adaptive_int8_full",
        ("B0", "128k"): "adaptive_int8_128k",
        ("B0", "64k"): "adaptive_int8_64k",
    }
    tag_map: dict[tuple[str, str], str] = {}
    if h4_csv is not None:
        tag_map.update(h4_tags)
    if h12_csv is not None:
        tag_map.update(h12_tags)

    unique_cats = {(r["dataset"], r["category"]) for r in per_cat_rows}
    expected_pairs = len(unique_cats) * len(tag_map)
    seen_pair_keys: set[tuple[str, str, str]] = set()
    duplicate_pairs = 0

    checks: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []
    group_diffs: dict[str, list[float]] = {}
    missing_refs = 0
    non_finite_values = 0
    byte_mismatches = 0
    unexplained_byte_mismatches = 0
    fixed_budget_col_mismatches = 0
    full_rank_max_abs_dk_top = 0
    max_aupro_diff = 0.0

    for r in per_cat_rows:
        stage1_tag = tag_map.get((r["arm"], r["budget"]))
        if stage1_tag is None:
            continue
        pkey = (r["dataset"], r["category"], stage1_tag)
        if pkey in seen_pair_keys:
            duplicate_pairs += 1
        seen_pair_keys.add(pkey)

        ref = locked.get(pkey)
        if ref is None:
            missing_refs += 1
            continue

        obs_aupro = float(r["aupro_05_pct"])
        ref_aupro = float(ref["aupro_05_pct"])
        if not (math.isfinite(obs_aupro) and math.isfinite(ref_aupro)):
            non_finite_values += 1
            continue

        obs_bytes = int(r["raw_bytes"])
        ref_bytes = int(ref["raw_bytes"])
        b_ok = obs_bytes == ref_bytes
        if not b_ok:
            byte_mismatches += 1

        # Reconcile exact SC3B byte formula from ranks + codec metadata
        side_mode, codec_name, use_qr = _codec_spec_for_arm(r["arm"])
        s7_cols_392 = int(r["cols_392"])
        s7_cols_784 = int(r["cols_784"])
        s7_full_392 = int(r.get("full_392", s7_cols_392))
        s7_full_784 = int(r.get("full_784", s7_cols_784))
        s7_side_392 = str(r.get("side_392", "top" if r["arm"] == "top_fp16_full" else "minor"))
        s7_side_784 = str(r.get("side_784", "top" if r["arm"] == "top_fp16_full" else "minor"))

        exp_obs_bytes = expected_sc3b_raw_bytes(
            side_mode=side_mode,
            codec=codec_name,
            use_qr=use_qr,
            cols_392=s7_cols_392,
            cols_784=s7_cols_784,
            full_392=s7_full_392,
            full_784=s7_full_784,
            side_392=s7_side_392,
            side_784=s7_side_784,
        )
        byte_explained = obs_bytes == exp_obs_bytes
        if ref["cols_392"] is not None and ref["full_392"] is not None:
            exp_ref_bytes = expected_sc3b_raw_bytes(
                side_mode=side_mode,
                codec=codec_name,
                use_qr=use_qr,
                cols_392=int(ref["cols_392"]),
                cols_784=int(ref["cols_784"]),
                full_392=int(ref["full_392"]),
                full_784=int(ref["full_784"]),
                side_392=str(ref["side_392"] or s7_side_392),
                side_784=str(ref["side_784"] or s7_side_784),
            )
            byte_explained = byte_explained and (ref_bytes == exp_ref_bytes) and (
                (obs_bytes - ref_bytes) == (exp_obs_bytes - exp_ref_bytes)
            )

            dk_392 = abs(s7_full_392 - int(ref["full_392"]))
            dk_784 = abs(s7_full_784 - int(ref["full_784"]))
            full_rank_max_abs_dk_top = max(full_rank_max_abs_dk_top, dk_392, dk_784)
            if r["budget"] in ("64k", "128k"):
                if s7_cols_392 != int(ref["cols_392"]) or s7_cols_784 != int(ref["cols_784"]):
                    fixed_budget_col_mismatches += 1
        else:
            # If legacy CSV lacked rank columns, require exact byte match
            byte_explained = byte_explained and b_ok

        if not byte_explained:
            unexplained_byte_mismatches += 1

        d_aupro = abs(obs_aupro - ref_aupro)
        max_aupro_diff = max(max_aupro_diff, d_aupro)
        group_diffs.setdefault(r["tag"], []).append(d_aupro)

        rec = {
            "dataset": r["dataset"],
            "category": r["category"],
            "stage7_tag": r["tag"],
            "stage1_tag": stage1_tag,
            "byte_match": b_ok,
            "byte_explained_by_rank_header": byte_explained,
            "obs_bytes": obs_bytes,
            "ref_bytes": ref_bytes,
            "aupro_diff_pp": d_aupro,
        }
        checks.append(rec)
        if (not b_ok) or (d_aupro > 0.05):
            outliers.append(rec)

    mean_abs_by_group = {g: float(np.mean(vals)) for g, vals in sorted(group_diffs.items())}
    max_group_mean_abs = max(mean_abs_by_group.values(), default=0.0)
    complete_keys = (
        len(checks) == expected_pairs
        and expected_pairs > 0
        and missing_refs == 0
        and duplicate_pairs == 0
        and non_finite_values == 0
    )

    passed = (
        complete_keys
        and byte_mismatches == 0
        and unexplained_byte_mismatches == 0
        and max_aupro_diff <= 0.05
    )
    status = "passed" if passed else "failed"

    return {
        "checked": True,
        "mode": parity_mode,
        "gpu_name": rt_fp.get("gpu_name"),
        "gpu_tier": gpu_tier,
        "status": status,
        "h4_csv": str(h4_csv) if h4_csv else None,
        "h12_csv": str(h12_csv) if h12_csv else None,
        "expected_pairs": expected_pairs,
        "n_pairs": len(checks),
        "missing_refs": missing_refs,
        "duplicate_pairs": duplicate_pairs,
        "non_finite_values": non_finite_values,
        "byte_mismatches": byte_mismatches,
        "unexplained_byte_mismatches": unexplained_byte_mismatches,
        "fixed_budget_col_mismatches": fixed_budget_col_mismatches,
        "full_rank_max_abs_dk_top": full_rank_max_abs_dk_top,
        "max_aupro_diff_pp": max_aupro_diff,
        "max_group_mean_abs_aupro_diff_pp": max_group_mean_abs,
        "mean_abs_aupro_diff_by_tag_pp": mean_abs_by_group,
        "outliers_vs_l4_exact": outliers[:30],
        "passed": passed,
    }


def _write_dev27_markdown_report(
    out_path: Path,
    per_cat_rows: list[dict[str, Any]],
    boot_summary: dict[str, dict[str, Any]],
    latency_rows: list[dict[str, Any]],
    decision: dict[str, Any],
    parity: dict[str, Any],
    *,
    encode_latency_rows: list[dict[str, Any]] | None = None,
    runtime_fp: dict[str, Any] | None = None,
) -> None:
    gpu_lbl = (
        f"{runtime_fp['gpu_name']} ({runtime_fp['compute_capability']}, tier={runtime_fp['gpu_tier']})"
        if runtime_fp is not None
        else "unknown"
    )
    lines = [
        "# STAGE 7 — SC203 B+ & v3 Optimization Report (Plan V3.1, Dev-27)",
        "",
        f"- **Execution Hardware:** `{gpu_lbl}`",
        f"- **Status:** `{decision['status']}` (`selected_arm={decision['selected_arm']}`)",
        f"- **Reason:** {decision['reason']}",
        f"- **Stage 1 Parity / Reference Check:** `{parity}`",
        "",
        "## 1. Main Dev-27 Equal-Macro Table (Mean & Max Bytes)",
        "| Budget | Arm | Raw KiB Mean (Max) | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev AUPRO@5** | SP5-Q25 | Pixel AP | Min sigma_min(W) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b_lbl, _ in BUDGET_SPECS:
        arms_here = ["top_fp16_full", *ARMS] if b_lbl == "full" else list(ARMS)
        for arm in arms_here:
            sub = [r for r in per_cat_rows if r["arm"] == arm and r["budget"] == b_lbl]
            if not sub:
                continue
            mv, vi, dev = _macro_mean(per_cat_rows, arm, b_lbl, "aupro_05_pct")
            _, _, sp5 = _macro_mean(per_cat_rows, arm, b_lbl, "small_aupro_05_pct")
            _, _, ap = _macro_mean(per_cat_rows, arm, b_lbl, "pixel_ap_pct")
            kb_mean = float(np.mean([r["raw_kib"] for r in sub]))
            kb_max = float(np.max([r["raw_kib"] for r in sub]))
            min_sig = float(np.min([r["min_sigma_min_W"] for r in sub]))
            lines.append(
                f"| `{b_lbl}` | `{arm}` | {kb_mean:.2f} ({kb_max:.2f}) | {mv:.2f}% | {vi:.2f}% | **{dev:.2f}%** | {sp5:.2f}% | {ap:.2f}% | {min_sig:.4f} |"
            )

    lines.extend([
        "",
        "## 2. Paired Image-Cluster Bootstrap Summary (10,000 Replicates, Replicate-Aligned 0.5/0.5)",
        "| Contrast | Family | Boot Mean (pp) | 95% CI (pp) | Bonf 97.5% CI (pp) | Finite Reps |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for cname, v in boot_summary.items():
        lines.append(
            f"| `{cname}` | `{v['family']}` | {v['boot_mean_pp']:+.3f} | "
            f"[{v['ci95_low_pp']:+.3f}, {v['ci95_high_pp']:+.3f}] | "
            f"[{v['bonf975_low_pp']:+.3f}, {v['bonf975_high_pp']:+.3f}] | "
            f"{v['n_finite_replicates']}/{v['n_resamples']} |"
        )

    b0_p50 = float(np.median([r["b0_p50_ms"] for r in latency_rows]))
    b1_p50 = float(np.median([r["b1_p50_ms"] for r in latency_rows]))
    b0_p95 = float(np.median([r["b0_p95_ms"] for r in latency_rows]))
    b1_p95 = float(np.median([r["b1_p95_ms"] for r in latency_rows]))
    lines.extend([
        "",
        f"## 3. D-05 Cold-Load Bank Latency Ablation on `{gpu_lbl}` (B0 QR vs B1 No-QR, Fresh-Bank Warmup)",
        f"- Paired median across categories×budgets on `{gpu_lbl}`: `B0` p50={b0_p50:.3f} ms (p95={b0_p95:.3f} ms) vs "
        f"`B1` p50={b1_p50:.3f} ms (p95={b1_p95:.3f} ms); amortized saving = {(b0_p50 - b1_p50) / 100.0:.4f} ms/img over 100 imgs.",
        "",
        "## 4. Geometry, Post-QR Build-Normal Energy (`tr(Q^T C_build Q) / tr(U_m^T C_build U_m)`) & Quantizer Diagnostics",
        "| Budget | Arm | Mean Cols (392/784) | Min sigma_min(W) | Max cond2(W) | Min \\|R_ii\\| | Max Orthonorm Err | Energy Ratio Mean (Max) | Mean ΔE vs C1 | S2 Ovfl / Bnd (%) | S1 Mean α | Row Encode p50 (ms) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    c1_by_key = {(r["dataset"], r["category"], r["budget"]): r for r in per_cat_rows if r["arm"] == "C1"}
    for b_lbl, _ in BUDGET_SPECS:
        for arm in ARMS:
            sub = [r for r in per_cat_rows if r["arm"] == arm and r["budget"] == b_lbl]
            if not sub:
                continue
            c392 = float(np.mean([r["cols_392"] for r in sub]))
            c784 = float(np.mean([r["cols_784"] for r in sub]))
            min_sig = float(np.min([r["min_sigma_min_W"] for r in sub]))
            max_cond = float(np.max([r["max_cond2_W"] for r in sub]))
            min_r = float(np.min([r["min_abs_R_ii"] for r in sub]))
            max_orth = float(np.max([r["max_orthonorm_err"] for r in sub]))
            er_mean = float(np.mean([r["mean_post_qr_energy_ratio"] for r in sub]))
            er_max = float(np.max([r.get("max_post_qr_energy_ratio", r["mean_post_qr_energy_ratio"]) for r in sub]))
            if arm in ("C0", "C1", "S1", "S2"):
                de_vals = []
                for r in sub:
                    c1_r = c1_by_key.get((r["dataset"], r["category"], b_lbl))
                    if c1_r is not None:
                        de_vals.append(0.5 * ((r["post_qr_energy_392"] - c1_r["post_qr_energy_392"]) + (r["post_qr_energy_784"] - c1_r["post_qr_energy_784"])))
                de_str = f"{float(np.mean(de_vals)):+.4e}" if de_vals else "N/A"
            else:
                de_str = "—"
            ovfl = 100.0 * float(np.mean([r["s2_overflow_rate"] for r in sub]))
            bnd = 100.0 * float(np.mean([r["s2_boundary_rate"] for r in sub]))
            ovfl_str = f"{ovfl:.2f} / {bnd:.2f}" if arm == "S2" else "—"
            alp_str = f"{float(np.mean([r['s1_mean_alpha'] for r in sub])):.3f}" if arm == "S1" else "—"
            enc_p50 = float(np.percentile([r["encode_ms"] for r in sub], 50))
            lines.append(
                f"| `{b_lbl}` | `{arm}` | {c392:.1f}/{c784:.1f} | {min_sig:.4f} | {max_cond:.3f} | {min_r:.4f} | "
                f"{max_orth:.4e} | {er_mean:.4f} ({er_max:.4f}) | {de_str} | {ovfl_str} | {alp_str} | {enc_p50:.2f} |"
            )

    if encode_latency_rows:
        c0_med = float(np.median([r["c0_p50_ms"] for r in encode_latency_rows]))
        c1_med = float(np.median([r["c1_p50_ms"] for r in encode_latency_rows]))
        paired_spd = float(np.median([r["p50_speedup_pct"] for r in encode_latency_rows]))
        agg_spd = 100.0 * (c0_med - c1_med) / max(c0_med, 1e-12)
        lines.extend([
            "",
            "## 5. Order-Unbiased Interleaved Encode Benchmark (`C0` 2D-DCT vs `C1` Left-DCT)",
            f"- Equal-weight median across {len(encode_latency_rows)} `(category × budget)` cells: "
            f"`C0` p50={c0_med:.3f} ms vs `C1` p50={c1_med:.3f} ms "
            f"(aggregate p50 speedup = **{agg_spd:+.2f}%**, median paired cell speedup = **{paired_spd:+.2f}%**, gate >= +10.0%).",
        ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Modes: preflight, pilot, dev27, postlock
# ---------------------------------------------------------------------------


def run_preflight(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    root_seed: int,
    *,
    out_subdir: str | None = None,
    allow_unsupported_device: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_fp = get_runtime_fingerprint(device)
    enforce_supported_runtime(runtime_fp, allow_unsupported_device=allow_unsupported_device)

    s7_dir = resolve_stage7_out_dir(drive_out, runtime_fp, out_subdir)
    s7_dir.mkdir(parents=True, exist_ok=True)

    lock_manifest = resolve_unique_artifact(
        drive_out,
        "stage4_lock_manifest.json",
        ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
    )
    if lock_manifest is None:
        raise FileNotFoundError(f"Could not locate stage4_lock_manifest.json under {drive_out}")
    core_ver = verify_stage4_core_hashes(lock_manifest)

    try:
        import scipy
        scipy_ver = scipy.__version__
    except Exception:
        scipy_ver = "unavailable"

    disk_free_gb = shutil.disk_usage(s7_dir).free / (1024 ** 3)
    gpu_name = runtime_fp["gpu_name"]
    preflight = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_V31_VERSION,
        "stage7_out_dir": str(s7_dir),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy_ver,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "runtime_fingerprint": runtime_fp,
        "free_disk_gb_at_out": round(disk_free_gb, 3),
        "datasets_dir_exists": datasets_dir.is_dir(),
        "manifests_dir_exists": manifests_dir.is_dir(),
        "root_seed": int(root_seed),
        "runner_sha256": _file_sha256(Path(__file__).resolve()),
        "config_hash": stable_dict_hash({
            "arms": ARMS,
            "budgets": BUDGET_SPECS,
            "s1_alphas": S1_ALPHA_GRID,
            "s2_gamma": S2_GAMMA,
            "root_seed": root_seed,
        }),
        "stage4_core_verification": core_ver,
    }
    _write_json_atomic(s7_dir / "preflight.json", preflight)
    print(
        f"[PREFLIGHT OK] GPU={gpu_name} ({runtime_fp['gpu_tier']}/{runtime_fp['compute_capability']}), "
        f"out={s7_dir.name}, core_files={core_ver['n_core_files_verified']}, disk={disk_free_gb:.1f} GB",
        flush=True,
    )
    return preflight


def summarize_pilot_post_qr_energy(per_cat_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare post-QR build-normal energy `E_S2 - E_C1` directly at matched rank across pilot cells."""
    by_key = {(r["dataset"], r["category"], r["arm"], r["budget"]): r for r in per_cat_rows}
    cells: list[dict[str, Any]] = []
    deltas_64k: list[float] = []

    for ds, cat in PILOT_CATEGORIES:
        for b_lbl, _ in BUDGET_SPECS:
            r_c1 = by_key.get((ds, cat, "C1", b_lbl))
            r_s2 = by_key.get((ds, cat, "S2", b_lbl))
            if r_c1 is None or r_s2 is None:
                continue
            for scale_lbl in ("392", "784"):
                m_c1 = int(r_c1[f"cols_{scale_lbl}"])
                m_s2 = int(r_s2[f"cols_{scale_lbl}"])
                e_true = float(r_c1.get(f"true_energy_{scale_lbl}", 0.0))
                e_c1 = float(r_c1[f"post_qr_energy_{scale_lbl}"])
                e_s2 = float(r_s2[f"post_qr_energy_{scale_lbl}"])
                diff = e_s2 - e_c1
                cell = {
                    "dataset": ds,
                    "category": cat,
                    "budget": b_lbl,
                    "scale": int(scale_lbl),
                    "rank_m_c1": m_c1,
                    "rank_m_s2": m_s2,
                    "rank_matched": m_c1 == m_s2,
                    "true_basis_build_energy": e_true,
                    "c1_post_qr_energy": e_c1,
                    "s2_post_qr_energy": e_s2,
                    "delta_s2_minus_c1": diff,
                }
                cells.append(cell)
                if b_lbl == "64k":
                    deltas_64k.append(diff)

    mean_delta_64k = float(np.mean(deltas_64k)) if deltas_64k else 0.0
    n_reduced_64k = sum(1 for d in deltas_64k if d < 0.0)
    return {
        "cells": cells,
        "n_cells_64k": len(deltas_64k),
        "n_reduced_64k": n_reduced_64k,
        "mean_delta_s2_minus_c1_64k": mean_delta_64k,
        "max_delta_s2_minus_c1_64k": float(np.max(deltas_64k)) if deltas_64k else 0.0,
        "energy_reduced_64k": bool(len(deltas_64k) > 0 and mean_delta_64k < 0.0),
    }


def _compute_pilot_self_hash(doc: dict[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "pilot_summary_sha256"}
    return stable_dict_hash(body)


def _enforce_pilot_gate_for_dev27(
    s7_dir: Path,
    *,
    allow_pilot_energy_regression: bool = False,
    pilot_override_reason: str | None = None,
    expected_pilot_sha256: str | None = None,
) -> dict[str, Any]:
    """Ensure `run_dev27` cannot bypass a failed or `review_required` pilot summary."""
    pilot_path = s7_dir / "pilot" / "pilot_summary.json"
    if not pilot_path.is_file():
        return {"pilot_summary_found": False, "status": "not_run"}

    p_doc = json.loads(pilot_path.read_text(encoding="utf-8"))
    declared_sha = p_doc.get("pilot_summary_sha256")
    if declared_sha and declared_sha != _compute_pilot_self_hash(p_doc):
        raise RuntimeError(f"Tampered or corrupted pilot_summary.json at {pilot_path}")

    p_status = str(p_doc.get("status", "passed" if p_doc.get("passed") else "failed"))
    if p_status == "failed" or p_doc.get("failures"):
        raise RuntimeError(
            f"Cannot run dev27: pilot failed hard checks ({p_doc.get('failures')}). Fix errors and re-run --mode pilot."
        )
    if p_status == "review_required":
        reason_clean = (pilot_override_reason or "").strip()
        if not allow_pilot_energy_regression or not reason_clean:
            raise RuntimeError(
                f"Cannot run dev27: pilot status is 'review_required' (S2 mean post-QR energy diff @64k >= 0). "
                f"Inspect {pilot_path}; to proceed after review, pass --allow-pilot-energy-regression "
                f"--pilot-override-reason '<reason>' --expected-pilot-sha256 {declared_sha}."
            )
        if not expected_pilot_sha256 or (declared_sha and expected_pilot_sha256 != declared_sha):
            raise RuntimeError(
                f"--expected-pilot-sha256 ({expected_pilot_sha256!r}) must match pilot_summary_sha256 ({declared_sha!r})."
            )
        return {
            "pilot_summary_found": True,
            "status": "overridden_review_required",
            "pilot_summary_sha256": declared_sha,
            "override_reason": reason_clean,
        }
    return {
        "pilot_summary_found": True,
        "status": p_status,
        "pilot_summary_sha256": declared_sha,
        "override_reason": p_doc.get("energy_override_reason"),
    }


def run_pilot(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    *,
    n_bootstrap: int = 10_000,
    allow_pilot_energy_regression: bool = False,
    pilot_override_reason: str | None = None,
    out_subdir: str | None = None,
    allow_unsupported_device: bool = False,
) -> dict[str, Any]:
    preflight = run_preflight(
        drive_out, datasets_dir, manifests_dir, ROOT_SEED,
        out_subdir=out_subdir, allow_unsupported_device=allow_unsupported_device,
    )
    runtime_fp = preflight["runtime_fingerprint"]
    s7_dir = Path(preflight["stage7_out_dir"])
    pilot_dir = s7_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(s7_dir / "checkpoints")
    contrasts = _locked_contrasts()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = _load_encoder_lazy(device)

    pilot_results: list[dict[str, Any]] = []
    for ds, cat in PILOT_CATEGORIES:
        res = _process_category_dev(
            ds, cat, datasets_dir, manifests_dir, s7_dir, encoder, device, ckpt, contrasts,
            runtime_fp=runtime_fp, n_bootstrap=n_bootstrap, run_emp_energy_check=True,
        )
        pilot_results.append(res)

    per_cat_rows = [r for res in pilot_results for r in res["per_cat_rows"]]
    _write_csv(pilot_dir / "pilot_per_cat.csv", per_cat_rows)

    # Hard pilot failure gates (NEVER use 2-class delta AUPRO to pick arms!)
    failures: list[str] = []
    for r in per_cat_rows:
        if not r["all_finite"]:
            failures.append(f"Non-finite maps in {r['dataset']}/{r['category']} {r['tag']}")
        if not r["feasible"]:
            failures.append(f"Budget exceeded in {r['dataset']}/{r['category']} {r['tag']}: {r['raw_bytes']} > {r['budget_bytes']}")
        if not r["zero_byte_vs_c1"]:
            failures.append(f"Byte mismatch vs C1 in {r['dataset']}/{r['category']} {r['tag']}")
        if r["arm"] in ("S1", "S2") and r["min_sigma_min_W"] < SIGMA_MIN_GATE:
            failures.append(f"sigma_min(W) < {SIGMA_MIN_GATE} in {r['dataset']}/{r['category']} {r['tag']}: {r['min_sigma_min_W']}")
        if r["max_emp_energy_diff"] is not None and r["max_emp_energy_diff"] > 1e-4:
            failures.append(f"Post-QR energy empirical check diff > 1e-4 in {r['dataset']}/{r['category']} {r['tag']}")

    for res in pilot_results:
        for cname, meta in res["boot_record"]["per_cat_meta"].items():
            if int(meta["n_finite"]) < n_bootstrap:
                failures.append(f"NaN bootstrap replicates in {res['dataset']}/{res['category']} {cname}: {meta['n_finite']}/{n_bootstrap}")

    parity = run_stage7_parity_check(drive_out, per_cat_rows, runtime_fp=runtime_fp)
    if parity.get("status") == "failed":
        failures.append(f"Stage 1 parity failed: {parity}")

    # Resume verification without local caches: reload directly from checkpoint + boot npz
    for ds, cat in PILOT_CATEGORIES:
        res_reloaded = _process_category_dev(
            ds, cat, datasets_dir, manifests_dir, s7_dir, encoder, device, ckpt, contrasts,
            runtime_fp=runtime_fp, n_bootstrap=n_bootstrap,
        )
        orig = next(x for x in pilot_results if x["dataset"] == ds and x["category"] == cat)
        for c in contrasts:
            cn = c["name"]
            if not np.array_equal(orig["boot_record"]["deltas"][cn], res_reloaded["boot_record"]["deltas"][cn]):
                failures.append(f"Resume bootstrap mismatch for {ds}/{cat} {cn}")

    energy_audit = summarize_pilot_post_qr_energy(per_cat_rows)
    reason_clean = (pilot_override_reason or "").strip()
    if failures:
        status = "failed"
        passed = False
    elif energy_audit["energy_reduced_64k"]:
        status = "passed"
        passed = True
    elif allow_pilot_energy_regression:
        if not reason_clean:
            raise ValueError("--allow-pilot-energy-regression requires a non-empty --pilot-override-reason")
        status = "passed_with_energy_override"
        passed = True
    else:
        status = "review_required"
        passed = False

    summary: dict[str, Any] = {
        "pilot_categories": list(PILOT_CATEGORIES),
        "runtime_fingerprint": runtime_fp,
        "same_spectra_c0_parity": "verified_bit_exact",
        "status": status,
        "passed": passed,
        "parity": parity,
        "s2_vs_c1_post_qr_energy": energy_audit,
        "energy_override_reason": reason_clean if status == "passed_with_energy_override" else None,
        "resume_verified": not any("Resume bootstrap mismatch" in f for f in failures),
        "failures": failures,
    }
    summary["pilot_summary_sha256"] = _compute_pilot_self_hash(summary)
    _write_json_atomic(pilot_dir / "pilot_summary.json", summary)
    verify_stage4_core_hashes(Path(preflight["stage4_core_verification"]["lock_manifest_path"]))
    if status == "failed":
        raise RuntimeError(f"Stage 7 pilot failed hard checks: {failures}")
    if status == "review_required":
        raise RuntimeError(
            f"Stage 7 pilot requires review before dev27: S2 mean post-QR energy diff vs C1 @64k = "
            f"{energy_audit['mean_delta_s2_minus_c1_64k']:+.6e} >= 0. Inspect {pilot_dir / 'pilot_summary.json'}; "
            f"to continue after verifying non-bug behavior, pass --allow-pilot-energy-regression "
            f"--pilot-override-reason '<reason>' --expected-pilot-sha256 {summary['pilot_summary_sha256']}."
        )
    print(f"[PILOT {status.upper()}] gpu={runtime_fp['gpu_tier']}, parity={parity['status']} ({parity['mode']}), dE_64k={energy_audit['mean_delta_s2_minus_c1_64k']:+.4e}", flush=True)
    return summary


def run_dev27(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    *,
    n_bootstrap: int = 10_000,
    allow_pilot_energy_regression: bool = False,
    pilot_override_reason: str | None = None,
    expected_pilot_sha256: str | None = None,
    overwrite_existing_lock: bool = False,
    out_subdir: str | None = None,
    allow_unsupported_device: bool = False,
) -> dict[str, Any]:
    preflight = run_preflight(
        drive_out, datasets_dir, manifests_dir, ROOT_SEED,
        out_subdir=out_subdir, allow_unsupported_device=allow_unsupported_device,
    )
    runtime_fp = preflight["runtime_fingerprint"]
    s7_dir = Path(preflight["stage7_out_dir"])
    pilot_gate = _enforce_pilot_gate_for_dev27(
        s7_dir,
        allow_pilot_energy_regression=allow_pilot_energy_regression,
        pilot_override_reason=pilot_override_reason,
        expected_pilot_sha256=expected_pilot_sha256,
    )
    dev_dir = s7_dir / "dev27"
    dev_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(s7_dir / "checkpoints")
    contrasts = _locked_contrasts()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = _load_encoder_lazy(device)

    all_results: list[dict[str, Any]] = []
    for ds in ("mvtec_ad", "visa"):
        for cat in DATASET_SOURCES[ds]["categories"]:
            res = _process_category_dev(
                ds, cat, datasets_dir, manifests_dir, s7_dir, encoder, device, ckpt, contrasts,
                runtime_fp=runtime_fp, n_bootstrap=n_bootstrap, run_emp_energy_check=((ds, cat) in PILOT_CATEGORIES),
            )
            all_results.append(res)

    per_cat_rows = [r for res in all_results for r in res["per_cat_rows"]]
    latency_rows = [r for res in all_results for r in res["latency_rows"]]
    encode_latency_rows = [r for res in all_results for r in res.get("encode_latency_rows", [])]
    boot_records = [res["boot_record"] for res in all_results]

    _write_csv(dev_dir / "stage7_dev27_per_cat.csv", per_cat_rows)
    _write_csv(dev_dir / "stage7_dev27_latency.csv", latency_rows)
    if encode_latency_rows:
        _write_csv(dev_dir / "stage7_dev27_encode_latency.csv", encode_latency_rows)

    boot_summary = aggregate_dev27_bootstrap(boot_records, contrasts)
    _write_json_atomic(dev_dir / "stage7_dev27_bootstrap.json", boot_summary)

    # Order-unbiased equal-weight p50 across all 27x3 (category x budget) interleaved encode cells
    if encode_latency_rows:
        c0_p50 = float(np.median([float(r["c0_p50_ms"]) for r in encode_latency_rows]))
        c1_p50 = float(np.median([float(r["c1_p50_ms"]) for r in encode_latency_rows]))
    else:
        c0_p50 = float(np.percentile([float(r["encode_ms"]) for r in per_cat_rows if r["arm"] == "C0"], 50))
        c1_p50 = float(np.percentile([float(r["encode_ms"]) for r in per_cat_rows if r["arm"] == "C1"], 50))
    c1_speedup = 100.0 * (c0_p50 - c1_p50) / max(c0_p50, 1e-12)

    parity = run_stage7_parity_check(drive_out, per_cat_rows, runtime_fp=runtime_fp)
    if parity.get("status") == "failed":
        raise RuntimeError(f"Stage 7 Dev-27 halted before lock: Stage 1 parity failed: {parity}")

    decision = evaluate_stage7_decision(per_cat_rows, boot_summary, encode_speedup_c1_p50_pct=c1_speedup)
    _write_json_atomic(dev_dir / "stage7_dev27_decision.json", decision)

    _write_dev27_markdown_report(
        dev_dir / "STAGE7_V3_OPTIM_REPORT.md",
        per_cat_rows,
        boot_summary,
        latency_rows,
        decision,
        parity,
        encode_latency_rows=encode_latency_rows,
        runtime_fp=runtime_fp,
    )

    core_ver_after = verify_stage4_core_hashes(Path(preflight["stage4_core_verification"]["lock_manifest_path"]))
    manifest_doc = build_stage7_manifest_doc(
        decision,
        core_ver_after,
        _file_sha256(Path(__file__).resolve()),
        stage1_parity={
            "same_spectra_c0_parity": "verified_bit_exact",
            "stage1_csv_comparison": parity,
        },
        pilot_gate=pilot_gate,
        runtime_fingerprint=runtime_fp,
    )
    manifest_out = s7_dir / "stage7_lock_v2_manifest.json"
    if manifest_out.is_file() and not overwrite_existing_lock:
        existing_doc = verify_stage7_manifest_file(manifest_out)
        if compute_manifest_semantic_hash(existing_doc) != compute_manifest_semantic_hash(manifest_doc):
            raise RuntimeError(
                f"Refusing to overwrite existing frozen {manifest_out} with differing semantic content "
                "(pass --overwrite-existing-v2-lock only if intentional)."
            )
    raw_manifest_sha = _write_json_atomic(manifest_out, manifest_doc)
    sidecar = manifest_out.with_suffix(".json.sha256")
    sidecar_tmp = sidecar.with_suffix(".sha256.tmp")
    sidecar_tmp.write_text(f"{raw_manifest_sha}  {manifest_out.name}\n", encoding="utf-8")
    sidecar_tmp.replace(sidecar)
    print(f"[DEV-27 COMPLETE] gpu={runtime_fp['gpu_tier']}, out={s7_dir.name}, status={decision['status']}, selected={decision['selected_arm']}", flush=True)
    return manifest_doc


def _write_postlock_markdown_report(
    out_path: Path,
    selected_arm: str,
    manifest_sha256: str | None,
    all_rows: list[dict[str, Any]],
    boot_out: dict[str, list[dict[str, Any]]],
) -> None:
    lines = [
        "# STAGE 7 — Post-Lock Re-Evaluation Report (NOT BLIND)",
        "",
        "> **Protocol Label:** `POST_LOCK_RE_EVALUATION_NOT_BLIND`. MPDD, MVTec LOCO, and MVTec AD 2 `test_public` were opened in Stage 4.",
        f"- **Frozen Manifest SHA-256:** `{manifest_sha256}`",
        f"- **Evaluated Arm:** `{selected_arm}` (vs `C0` and `top_fp16_full`)",
        "",
        "## Dataset Summary (Equal-Category Mean)",
        "| Dataset | Subset | Budget | Arm | Raw KiB Mean (Max) | AUPRO@5 | Pixel AP | I-AUROC |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    seen_groups: list[tuple[str, str, str, str]] = []
    for r in all_rows:
        g = (r["dataset"], r["subset"], r["budget"], r["arm"])
        if g not in seen_groups:
            seen_groups.append(g)
    for ds_name, sname, b_lbl, arm in seen_groups:
        sub = [r for r in all_rows if (r["dataset"], r["subset"], r["budget"], r["arm"]) == (ds_name, sname, b_lbl, arm)]
        kb_m = float(np.mean([r["raw_kib"] for r in sub]))
        kb_x = float(np.max([r["raw_kib"] for r in sub]))
        au = float(np.mean([r["aupro_05_pct"] for r in sub]))
        ap = float(np.mean([r["pixel_ap_pct"] for r in sub]))
        ia_vals = [float(r["image_auroc_pct"]) for r in sub if r.get("image_auroc_pct") is not None]
        ia_str = f"{float(np.mean(ia_vals)):.2f}%" if ia_vals else "N/A"
        lines.append(f"| `{ds_name}` | `{sname}` | `{b_lbl}` | `{arm}` | {kb_m:.2f} ({kb_x:.2f}) | **{au:.2f}%** | {ap:.2f}% | {ia_str} |")

    lines.extend([
        "",
        "## Post-Lock Paired Bootstrap Summary",
        "| Dataset | Subset | Contrast | Boot Mean (pp) | 95% CI (pp) | Finite Reps |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ])
    for ds_sub, items in boot_out.items():
        for b in items:
            lines.append(
                f"| `{b['dataset']}` | `{b['subset']}` | `{b['contrast']}` | {b['boot_mean_pp']:+.3f} | "
                f"[{b['ci95_low_pp']:+.3f}, {b['ci95_high_pp']:+.3f}] | {b['n_finite']} |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_postlock(
    drive_out: Path,
    datasets_dir: Path,
    manifest_path: Path,
    *,
    n_bootstrap: int = 10_000,
    force_if_v1: bool = False,
    out_subdir: str | None = None,
    allow_unsupported_device: bool = False,
) -> dict[str, Any]:
    """Post-lock re-evaluation on MPDD, LOCO, AD 2 test_public for the single frozen arm."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_fp = get_runtime_fingerprint(device)
    enforce_supported_runtime(runtime_fp, allow_unsupported_device=allow_unsupported_device)

    lock_manifest_v1 = resolve_unique_artifact(
        drive_out,
        "stage4_lock_manifest.json",
        ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
    )
    if lock_manifest_v1 is None:
        raise FileNotFoundError(f"Could not locate stage4_lock_manifest.json under {drive_out}")
    verify_stage4_core_hashes(lock_manifest_v1)

    manifest = verify_stage7_manifest_file(manifest_path)
    selected_arm = str(manifest["selected_v3_arm"])
    if selected_arm == "C0" and not force_if_v1:
        print("[POSTLOCK SKIP] Manifest retained lock v1 (C0); pass --force-postlock to re-evaluate C0.", flush=True)
        return {"skipped": True, "reason": "retained_lock_v1"}

    s7_dir = manifest_path.parent if out_subdir is None else resolve_stage7_out_dir(drive_out, runtime_fp, out_subdir)
    post_dir = s7_dir / "postlock"
    post_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(s7_dir / "checkpoints")
    runner_sha = _file_sha256(Path(__file__).resolve())

    encoder = _load_encoder_lazy(device)

    arms_eval = tuple(dict.fromkeys([selected_arm, "C0", "top_fp16_full"]))
    post_contrasts = [
        {"name": f"POSTLOCK_{b}_{selected_arm}_vs_C0", "tag_a": f"{selected_arm}_{b}", "tag_b": f"C0_{b}", "family": "postlock_vs_c0", "budget": b}
        for b, _ in BUDGET_SPECS
        if selected_arm != "C0"
    ] + [
        {"name": f"POSTLOCK_full_{selected_arm}_vs_top_fp16_full", "tag_a": f"{selected_arm}_full", "tag_b": "top_fp16_full", "family": "postlock_vs_fp16", "budget": "full"},
    ]

    all_rows: list[dict[str, Any]] = []
    boot_out: dict[str, list[dict[str, Any]]] = {}
    mpdd_manifest_shas: dict[str, str] = {}

    # 1) MPDD, 2) MVTec LOCO (all/structural/logical), 3) MVTec AD 2 test_public
    ext_specs = [
        ("mpdd", DATASET_SOURCES["mpdd"]["categories"]),
        ("mvtec_loco", DATASET_SOURCES["mvtec_loco"]["categories"]),
        ("mvtec_ad2", DATASET_SOURCES["mvtec_ad2"]["categories"]),
    ]
    for ds_name, cats in ext_specs:
        ds_root = datasets_dir / ds_name
        ds_boots: dict[str, list[dict[str, Any]]] = {}
        for cat in cats:
            mpdd_m_file: Path | None = None
            split_m_sha: str | None = None
            if ds_name == "mpdd":
                mpdd_m_file = resolve_mpdd_locked_manifest(drive_out, cat)
                split_m_sha = _file_sha256(mpdd_m_file)
                mpdd_manifest_shas[cat] = split_m_sha

            unit_id = f"stage7_postlock/{ds_name}__{cat}"
            kspec = {
                "protocol": PROTOCOL_V31_VERSION,
                "runner_sha256": runner_sha,
                "runtime_fingerprint_sha256": runtime_fp["fingerprint_sha256"],
                "manifest_sha": manifest.get("manifest_sha256"),
                "split_manifest_sha256": split_m_sha,
                "ds": ds_name,
                "cat": cat,
                "arm": selected_arm,
                "n_boot": int(n_bootstrap),
            }
            cached_post = ckpt.load(unit_id, kspec)
            if cached_post is not None:
                all_rows.extend(cached_post["rows"])
                for sname, boot_sha in cached_post["boot_npzs"].items():
                    npz_p = post_dir / "boot" / f"{ds_name}__{cat}__{sname}.npz"
                    deltas = load_category_boot_npz(npz_p, boot_sha)
                    ds_boots.setdefault(sname, []).append({"dataset": f"{ds_name}__{sname}", "category": cat, "deltas": deltas})
                print(f"[SKIP POSTLOCK DONE] {ds_name}/{cat}", flush=True)
                continue

            if ds_name == "mpdd":
                assert mpdd_m_file is not None
                cat_dir = _find_category_dir(ds_root, cat)
                sp = load_locked_manifest_split(mpdd_m_file, cat_dir.parent)
                test_key = "test"
            elif ds_name == "mvtec_loco":
                sp = load_mvtec_loco_split(ds_root, cat)
                test_key = "test"
            else:
                sp = load_mvtec_ad2_split(ds_root, cat)
                test_key = "test_public"

            raw_test_paths = sp["splits"][test_key]["paths"]
            all_test_ids = sp["splits"][test_key].get("ids") or [
                p.relative_to(ds_root).as_posix() for p in raw_test_paths
            ]

            tmp_mm = _stage7_tmp_dir("tmp_stage7_post_mm", f"{ds_name}__{cat}")
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = _extract_tokens_lazy(sp["splits"]["build"]["paths"], encoder, device, "full-frame", tmp_mm / "build")
            tf = _extract_tokens_lazy(raw_test_paths, encoder, device, "full-frame", tmp_mm / "test")
            b_toks = [bf["sub_392"], bf["sub_784"]]
            t_toks = [tf["sub_392"], tf["sub_784"]]
            sps = [fit_pca_spectrum(b_toks[0], device=device), fit_pca_spectrum(b_toks[1], device=device)]
            covs = [compute_build_cov_f64(b_toks[0], device=device)[1], compute_build_cov_f64(b_toks[1], device=device)[1]]

            dtypes = np.asarray(sp["defect_types"]) if ds_name == "mvtec_loco" else None
            subsets = (
                [
                    ("all", np.ones(len(dtypes), dtype=bool)),
                    ("structural", (dtypes == "good") | (dtypes == "structural_anomalies")),
                    ("logical", (dtypes == "good") | (dtypes == "logical_anomalies")),
                ]
                if dtypes is not None
                else [("all" if ds_name == "mpdd" else "test_public", np.ones(len(sp["labels"]), dtype=bool))]
            )
            evs: dict[str, ExtendedLocalization] = {}
            for sname, km in subsets:
                sub_masks = sp["masks"][km]
                sub_vloc = sp["valid_loc"][km]
                evs[sname] = ExtendedLocalization(sub_masks[sub_vloc] if not sub_vloc.all() else sub_masks).on_device(device)

            maps_by_sub: dict[str, dict[str, np.ndarray]] = {sname: {} for sname, _ in subsets}
            cat_rows: list[dict[str, Any]] = []

            for arm in arms_eval:
                for b_lbl, b_bytes in _arm_budgets(arm):
                    tag = _tag_name(arm, b_lbl)
                    enc = encode_stage7_bank(sps, covs, arm, b_bytes)
                    audit = audit_decoded_bank_geometry(enc["payload"], enc["true_bases"], covs, device)
                    sc, mp = score_multiscale_bank(t_toks, audit["loaded_bank"], device)
                    mp_np = mp.detach().cpu().numpy().astype(np.float32)
                    for sname, km in subsets:
                        idx_t = torch.as_tensor(km, device=device)
                        met = evaluate_predictions(
                            sp["labels"][km], sp["masks"][km], sc[idx_t], mp[idx_t], device, evaluator=evs[sname]
                        )
                        cat_rows.append({
                            "evaluation_tag": "POST_LOCK_RE_EVALUATION_NOT_BLIND",
                            "dataset": ds_name,
                            "subset": sname,
                            "category": cat,
                            "split_manifest_sha256": split_m_sha,
                            "arm": arm,
                            "budget": b_lbl,
                            "tag": tag,
                            "raw_kib": float(enc["raw_bytes"]) / 1024.0,
                            "min_sigma_min_W": float(audit["min_sigma_min_W"]),
                            "aupro_05_pct": 100.0 * float(met["aupro_05"]),
                            "pixel_ap_pct": 100.0 * float(met["pixel_ap"]),
                            "image_auroc_pct": (100.0 * float(met["image_auroc"])) if met.get("image_auroc") is not None else None,
                        })
                        maps_by_sub[sname][tag] = mp_np[km]

            boot_npzs: dict[str, str] = {}
            for sname, km in subsets:
                sub_ids = [all_test_ids[i] for i, keep in enumerate(km.tolist()) if keep]
                b_rec = compute_category_bootstrap_vectors(
                    f"{ds_name}__{sname}", cat, sp["masks"][km], sp["labels"][km],
                    maps_by_sub[sname], post_contrasts,
                    valid_loc=sp["valid_loc"][km], image_ids=sub_ids, n_resamples=n_bootstrap,
                )
                ds_boots.setdefault(sname, []).append(b_rec)
                npz_p = post_dir / "boot" / f"{ds_name}__{cat}__{sname}.npz"
                boot_npzs[sname] = save_category_boot_npz(npz_p, b_rec["deltas"])

            ckpt.save(unit_id, kspec, {"rows": cat_rows, "boot_npzs": boot_npzs})
            all_rows.extend(cat_rows)

            shutil.rmtree(tmp_mm, ignore_errors=True)
            del bf, tf, maps_by_sub, evs
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        for sname, recs in ds_boots.items():
            agg_list: list[dict[str, Any]] = []
            for c in post_contrasts:
                cn = c["name"]
                stack = np.stack([r["deltas"][cn] for r in recs], axis=0)
                rep = np.mean(stack, axis=0)
                fin = rep[np.isfinite(rep)]
                agg_list.append({
                    "dataset": ds_name,
                    "subset": sname,
                    "contrast": cn,
                    "n_finite": int(fin.size),
                    "boot_mean_pp": float(np.mean(fin)),
                    "ci95_low_pp": float(np.percentile(fin, 2.5)),
                    "ci95_high_pp": float(np.percentile(fin, 97.5)),
                })
            boot_out[f"{ds_name}__{sname}"] = agg_list

    verify_stage4_core_hashes(lock_manifest_v1)
    _write_csv(post_dir / "stage7_postlock_per_cat.csv", all_rows)
    _write_json_atomic(post_dir / "stage7_postlock_bootstrap.json", boot_out)
    _write_json_atomic(post_dir / "postlock_meta.json", {
        "evaluation_tag": "POST_LOCK_RE_EVALUATION_NOT_BLIND",
        "manifest_sha256": manifest.get("manifest_sha256"),
        "selected_arm": selected_arm,
        "mpdd_locked_manifest_sha256": mpdd_manifest_shas,
    })
    _write_postlock_markdown_report(
        post_dir / "STAGE7_POSTLOCK_REPORT.md",
        selected_arm,
        manifest.get("manifest_sha256"),
        all_rows,
        boot_out,
    )
    print(f"[POSTLOCK COMPLETE] Written to {post_dir} (tagged POST-LOCK RE-EVALUATION)", flush=True)
    return {"rows": len(all_rows), "bootstrap": boot_out}


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 7 SC203 B+ & v3 Optimization Runner (Plan V3.1)")
    ap.add_argument("--mode", required=True, choices=["preflight", "pilot", "dev27", "postlock"])
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--manifest", type=Path, default=None, help="Required for --mode postlock")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--force-postlock", action="store_true")
    ap.add_argument("--allow-pilot-energy-regression", action="store_true")
    ap.add_argument("--pilot-override-reason", type=str, default=None)
    ap.add_argument("--expected-pilot-sha256", type=str, default=None)
    ap.add_argument("--overwrite-existing-v2-lock", action="store_true")
    ap.add_argument("--out-subdir", type=str, default=None, help="Defaults to 09_stage7_v3_optim")
    ap.add_argument("--allow-unsupported-device", action="store_true")
    args = ap.parse_args()

    if args.mode == "preflight":
        run_preflight(
            args.drive_out, args.datasets_dir, args.manifests_dir, ROOT_SEED,
            out_subdir=args.out_subdir, allow_unsupported_device=args.allow_unsupported_device,
        )
    elif args.mode == "pilot":
        run_pilot(
            args.drive_out,
            args.datasets_dir,
            args.manifests_dir,
            n_bootstrap=args.bootstrap,
            allow_pilot_energy_regression=args.allow_pilot_energy_regression,
            pilot_override_reason=args.pilot_override_reason,
            out_subdir=args.out_subdir,
            allow_unsupported_device=args.allow_unsupported_device,
        )
    elif args.mode == "dev27":
        run_dev27(
            args.drive_out,
            args.datasets_dir,
            args.manifests_dir,
            n_bootstrap=args.bootstrap,
            allow_pilot_energy_regression=args.allow_pilot_energy_regression,
            pilot_override_reason=args.pilot_override_reason,
            expected_pilot_sha256=args.expected_pilot_sha256,
            overwrite_existing_lock=args.overwrite_existing_v2_lock,
            out_subdir=args.out_subdir,
            allow_unsupported_device=args.allow_unsupported_device,
        )
    elif args.mode == "postlock":
        rt_fp = get_runtime_fingerprint(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        default_s7_dir = resolve_stage7_out_dir(args.drive_out, rt_fp, args.out_subdir)
        mpath = args.manifest or (default_s7_dir / "stage7_lock_v2_manifest.json")
        run_postlock(
            args.drive_out, args.datasets_dir, mpath,
            n_bootstrap=args.bootstrap, force_if_v1=args.force_postlock,
            out_subdir=args.out_subdir, allow_unsupported_device=args.allow_unsupported_device,
        )


if __name__ == "__main__":
    main()
