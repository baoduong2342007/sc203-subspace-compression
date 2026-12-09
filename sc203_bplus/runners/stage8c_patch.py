"""Stage 8C Patch Runner (Strictly Additive, NVIDIA L4 GPU).

Closes the two highest-ROI reviewer controls identified in the Stage 8 Antigravity x Codex audit
without touching any Stage 4 locked core files or existing Stage 8/8B runners/outputs:

1) Tightly-packed FP16 RP-PCA (`encode_rp_pca_bank_tight`):
   Fixes the conservative non-looping `+56` step cap in `stage8_baselines.encode_rp_pca_bank`
   by using exact synchronized binary search + local neighborhood refinement to maximize `d_rp <= D`
   under the exact per-class serialized byte caps (`65,536 B`, `131,072 B`, `262,144 B`), keeping
   identical projection seed, FP16 precision, `tau=0.99`, container format (`S8RP`), and decoder.
   Evaluated on Dev-27 (10k image-cluster bootstrap + stratified BCa/sign-flip/WTL), KolektorSDD2,
   and External (MPDD, MVTec LOCO, MVTec AD 2 test_public).

2) External uncompressed `top_fp16_full` Small-AUPRO@5% reference + prespecified contrast:
   In the SAME single feature-extraction pass over MPDD, MVTec LOCO (`all`/`structural`/`logical`),
   and MVTec AD 2 `test_public`, evaluates `top_fp16_full`, `Bplus_int8`, `S2_gptq_int4`, and
   `rp_pca_tight_fp16`, computing exact 10k paired image-cluster bootstrap CIs for the prespecified
   small-defect contrast `S2_64k - top_fp16_full` on `Small-AUPRO@5%` (with exact region & class counts).

All outputs write strictly under `<drive_out>/10_stage8_paper_closure/session5_stage8c_patch/`.
"""

from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from scipy import ndimage
import torch

from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    ensure_dataset,
    load_mpdd_split,
    load_mvtec_ad2_split,
    load_mvtec_loco_split,
)
from sc203_bplus.metrics import (
    ExtendedLocalization,
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    evaluate_predictions,
)
from sc203_bplus.runners.stage7_v3_optim import (
    compute_build_cov_f64,
    compute_category_bootstrap_vectors,
    enforce_supported_runtime,
    get_runtime_fingerprint,
    resolve_mpdd_locked_manifest,
    seed_for_category,
    verify_stage4_core_hashes,
)
from sc203_bplus.stage8_baselines import (
    MAGIC_RP_PCA,
    _flatten_tokens,
    _rp_orthogonal_matrix,
    _serialize_s8_container,
    encode_rp_pca_bank,
    load_rp_pca_bank,
    score_rp_pca_bank,
)
from sc203_bplus.stage8_mechanisms import (
    encode_stage8_subspace_bank,
    ensure_kolektorsdd2,
    load_kolektorsdd2_split,
    stratified_class_level_inference,
)
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)

STAGE8C_PROTOCOL_VERSION = "sc203-stage8c-rppca-tight-ext-fp16-2026-12"
STAGE8_ROOT_SEED = 20308
BUDGET_CAPS: dict[str, int] = {"64k": 65_536, "128k": 131_072, "256k": 262_144}
STAGE8C_BUDGETS = ("64k", "128k", "256k")
EQ_MARGIN_PP = 0.50


def _rp_orthogonal_matrix_f64(dim: int, d_rp: int, seed: int, device: torch.device) -> torch.Tensor:
    """Exact float64 counterpart of `_rp_orthogonal_matrix` using identical CPU PRNG draw."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g = torch.randn((dim, d_rp), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1.0
    q = q * signs[None, :]
    return q.to(device=device, dtype=torch.float64)


def _estimate_rp_pca_bytes_from_cov(
    mus_f64: list[torch.Tensor],
    covs_f64: list[torch.Tensor],
    dims: list[int],
    cur_drps: list[int],
    *,
    ev_threshold: float,
    scale_weights: tuple[float, ...],
    seed: int,
    device: torch.device,
) -> int:
    """Exact serialized byte count for candidate `cur_drps` using `P^T Sigma P` (~0.5 ms)."""
    scale_metas: list[dict[str, Any]] = []
    ordered_arrs: list[np.ndarray] = []
    for s_idx, (mu_x, cov_x, dim, d_rp) in enumerate(
        zip(mus_f64, covs_f64, dims, cur_drps, strict=True)
    ):
        rp_seed = seed + 997 * s_idx
        p_mat = _rp_orthogonal_matrix_f64(dim, d_rp, rp_seed, device)
        cov_y = p_mat.T @ cov_x @ p_mat
        cov_y = 0.5 * (cov_y + cov_y.T)
        evals = torch.linalg.eigvalsh(cov_y).flip(0).clamp_min(0.0)
        tot = float(evals.sum().item())
        if tot <= 0.0:
            k_top = 1
        else:
            csum = torch.cumsum(evals, dim=0) / tot
            idx = torch.nonzero(csum >= ev_threshold, as_tuple=False)
            k_top = int(idx[0].item()) + 1 if idx.numel() > 0 else d_rp
        k_top = max(1, min(d_rp, k_top))
        k_minor = d_rp - k_top
        side = "minor" if k_minor < k_top else "top"
        m_cols = k_top if side == "top" else k_minor

        # Build exact metadata and byte-accurate empty buffers for container sizing
        mu_nbytes = int(d_rp * 2)
        basis_nbytes = int(d_rp * m_cols * 2)
        sm = {
            "dim": int(dim),
            "d_rp": int(d_rp),
            "rp_seed": int(rp_seed),
            "side": side,
            "m": int(m_cols),
            "k_top": int(k_top),
            "arrays": {
                "basis": {"dtype": "float16", "shape": [int(d_rp), int(m_cols)], "nbytes": basis_nbytes},
                "mu": {"dtype": "float16", "shape": [int(d_rp)], "nbytes": mu_nbytes},
            },
        }
        scale_metas.append(sm)
        ordered_arrs.append(np.empty((d_rp, m_cols), dtype=np.float16))
        ordered_arrs.append(np.empty((d_rp,), dtype=np.float16))

    header = {"v": 1, "kind": "rp_pca_fp16", "sw": list(scale_weights), "scales": scale_metas}
    payload = _serialize_s8_container(MAGIC_RP_PCA, header, ordered_arrs)
    return len(payload)


def encode_rp_pca_bank_tight(
    build_tokens_per_scale: list[torch.Tensor],
    *,
    budget_bytes: int,
    device: torch.device,
    ev_threshold: float = 0.99,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    seed: int = 20308,
    precomputed_covs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    local_refine_window: int = 16,
) -> dict[str, Any]:
    """Tightly-packed FP16 RP-PCA bank maximizing synchronized `d_rp <= min(dims)` under `budget_bytes`.

    Predeclared size-only rule:
    - Uses identical projection seed (`seed + 997 * s_idx`), orthonormal `_rp_orthogonal_matrix`,
      FP16 storage, `ev_threshold=0.99`, adaptive side selection, and `S8RP` container format
      as `stage8_baselines.encode_rp_pca_bank`.
    - Finds the largest synchronized `d_rp` in `[16, min(dims)]` such that exact serialized
      container length `<= budget_bytes` via binary search + upward local neighborhood check,
      then fits and packs the winning `d_rp` via the exact token projection + `fit_pca_spectrum`.
    """
    dims = [int(_flatten_tokens(t).shape[1]) for t in build_tokens_per_scale]
    max_drp = min(dims)
    min_drp = min(16, max_drp)

    if precomputed_covs is None:
        cov_pairs = [compute_build_cov_f64(_flatten_tokens(t), device=device) for t in build_tokens_per_scale]
    else:
        cov_pairs = precomputed_covs
    mus_f64 = [p[0].to(device=device, dtype=torch.float64) for p in cov_pairs]
    covs_f64 = [p[1].to(device=device, dtype=torch.float64) for p in cov_pairs]

    size_cache: dict[int, int] = {}

    def _est_size(drp: int) -> int:
        if drp not in size_cache:
            size_cache[drp] = _estimate_rp_pca_bytes_from_cov(
                mus_f64,
                covs_f64,
                dims,
                [drp] * len(dims),
                ev_threshold=ev_threshold,
                scale_weights=scale_weights,
                seed=seed,
                device=device,
            )
        return size_cache[drp]

    # Binary search largest feasible synchronized d_rp in [min_drp, max_drp]
    lo, hi = min_drp, max_drp
    best_drp = min_drp
    if _est_size(hi) <= budget_bytes:
        best_drp = hi
    else:
        while lo <= hi:
            mid = (lo + hi) // 2
            if _est_size(mid) <= budget_bytes:
                best_drp = mid
                lo = mid + 1
            else:
                hi = mid - 1
        # Guard against small +-1 adaptive-rank non-monotonicity right above binary search boundary
        upper_probe = min(max_drp, best_drp + int(local_refine_window))
        for cand in range(best_drp + 1, upper_probe + 1):
            if _est_size(cand) <= budget_bytes:
                best_drp = cand

    def _fit_and_pack_exact(drp_val: int) -> tuple[bytes, dict[str, Any]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        for s_idx, tok in enumerate(build_tokens_per_scale):
            flat = _flatten_tokens(tok)
            dim = int(flat.shape[1])
            rp_seed = seed + 997 * s_idx
            p_mat = _rp_orthogonal_matrix(dim, drp_val, rp_seed, device)
            n_tot = int(flat.shape[0])
            proj_chunks = []
            for st in range(0, n_tot, 16384):
                proj_chunks.append((flat[st : st + 16384].to(device=device, dtype=torch.float32) @ p_mat).cpu())
            proj_all = torch.cat(proj_chunks, dim=0)
            sp = fit_pca_spectrum(proj_all, device=device, ev_threshold=ev_threshold)
            side = sp.adaptive_side
            m_cols = sp.k_top if side == "top" else sp.k_minor
            u_sel = sp.evecs[:, :m_cols] if side == "top" else sp.evecs[:, drp_val - m_cols :]
            arrs = {
                "mu": np.ascontiguousarray(sp.mu.numpy().astype(np.float16)),
                "basis": np.ascontiguousarray(u_sel.numpy().astype(np.float16)),
            }
            sm = {
                "dim": dim,
                "d_rp": int(drp_val),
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

    # Exact fit & pack with strict byte-cap guarantee
    cur_drp = best_drp
    payload, header = _fit_and_pack_exact(cur_drp)
    while len(payload) > budget_bytes and cur_drp > min_drp:
        cur_drp -= 1
        payload, header = _fit_and_pack_exact(cur_drp)

    # One final check at cur_drp + 1 in case float32 token projection yielded 1 fewer column than cov estimate
    if cur_drp < max_drp and len(payload) <= budget_bytes:
        cand_payload, cand_header = _fit_and_pack_exact(cur_drp + 1)
        if len(cand_payload) <= budget_bytes:
            cur_drp += 1
            payload, header = cand_payload, cand_header

    return {
        "payload": payload,
        "header": header,
        "raw_bytes": len(payload),
        "slack_bytes": int(budget_bytes) - len(payload),
        "feasible": len(payload) <= budget_bytes,
        "d_rp_per_scale": [int(cur_drp)] * len(dims),
        "m_per_scale": [int(s["m"]) for s in header["scales"]],
        "sides_per_scale": [str(s["side"]) for s in header["scales"]],
        "payload_sha256": sha256(payload).hexdigest(),
    }


def _fast_small_q25_aupro_curve_per_image(
    masks: np.ndarray,
    maps: np.ndarray,
    *,
    fpr_cap: float = 0.05,
    n_bins: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Per-image curves for Q25 Small-AUPRO@5% matching `ExtendedLocalization` exactly.

    Background pixels are all `~masks` pixels (identical to all-region AUPRO), while foreground
    regions are restricted to connected components (8-connectivity) with `area <= Q25(all_areas)`.
    """
    n_imgs = masks.shape[0]
    maps_f = np.asarray(maps, dtype=np.float64)
    masks_b = np.asarray(masks, dtype=bool)
    bg_flat = maps_f[~masks_b]
    if bg_flat.size == 0:
        raise ValueError("No background pixels for small-defect bootstrap")

    # Compute exact global Q25 area threshold matching ExtendedLocalization
    per_img_labels: list[tuple[np.ndarray, int]] = []
    all_areas: list[int] = []
    for i in range(n_imgs):
        m_i = masks_b[i]
        if m_i.any():
            labeled, count = ndimage.label(m_i, structure=np.ones((3, 3), dtype=bool))
            per_img_labels.append((labeled, int(count)))
            for r_id in range(1, count + 1):
                all_areas.append(int((labeled == r_id).sum()))
        else:
            per_img_labels.append((np.zeros(m_i.shape, dtype=np.int32), 0))

    if not all_areas:
        raise ValueError("No anomaly regions for small-defect bootstrap")

    q25_thresh = float(np.quantile(np.asarray(all_areas, dtype=np.float64), 0.25))

    q1_end = max(0.0, 1.0 - fpr_cap * 3.0)
    q2_end = max(0.0, 1.0 - fpr_cap * 8.0)
    q_parts = [np.linspace(1.0, q1_end, n_bins)]
    if q1_end > q2_end:
        q_parts.append(np.linspace(q1_end, q2_end, 128)[1:])
    if q2_end > 0.0:
        q_parts.append(np.linspace(q2_end, 0.0, 64)[1:])
    q_grid = np.concatenate(q_parts)

    thresholds = np.quantile(bg_flat, q_grid)
    thresholds = np.concatenate([thresholds, [float(maps_f.max()), float(maps_f.min())]])
    thresholds = np.unique(thresholds)[::-1]
    m_thr = len(thresholds)

    bg_counts = np.zeros((n_imgs, m_thr), dtype=np.float64)
    bg_totals = np.zeros(n_imgs, dtype=np.float64)
    reg_overlap_sums = np.zeros((n_imgs, m_thr), dtype=np.float64)
    reg_counts = np.zeros(n_imgs, dtype=np.float64)
    total_small_regions = 0

    for i in range(n_imgs):
        m_i = masks_b[i]
        s_i = maps_f[i]
        bg_vals = s_i[~m_i]
        bg_totals[i] = float(bg_vals.size)
        if bg_vals.size > 0:
            bg_sorted = np.sort(bg_vals)
            idx = np.searchsorted(bg_sorted, thresholds, side="left")
            bg_counts[i] = (bg_vals.size - idx).astype(np.float64)

        labeled, count = per_img_labels[i]
        if count > 0:
            sm_here = 0
            for r_id in range(1, count + 1):
                r_vals = s_i[labeled == r_id]
                r_area = int(r_vals.size)
                if r_area <= q25_thresh:
                    sm_here += 1
                    r_sorted = np.sort(r_vals)
                    idx_r = np.searchsorted(r_sorted, thresholds, side="left")
                    reg_overlap_sums[i] += (r_area - idx_r).astype(np.float64) / float(r_area)
            reg_counts[i] = float(sm_here)
            total_small_regions += sm_here

    return bg_counts, bg_totals, reg_overlap_sums, reg_counts, total_small_regions


def compute_category_small_aupro_bootstrap_vectors(
    dataset: str,
    category: str,
    masks: np.ndarray,
    labels: np.ndarray,
    maps_by_tag: dict[str, np.ndarray],
    contrasts: list[dict[str, str]],
    *,
    n_resamples: int = 10_000,
    fpr_cap: float = 0.05,
    n_bins: int = 512,
    root_seed: int = STAGE8_ROOT_SEED,
) -> dict[str, Any]:
    """Paired image-cluster bootstrap replicate vectors for Q25 Small-AUPRO@5%."""
    masks_b = np.asarray(masks, dtype=bool)
    labels_arr = np.asarray(labels, dtype=np.int64).ravel()
    v_loc = ~((labels_arr == 1) & (~masks_b.reshape(len(labels_arr), -1).any(axis=1)))
    masks_eval = masks_b[v_loc] if not v_loc.all() else masks_b
    n_imgs = int(masks_eval.shape[0])

    cat_seed = seed_for_category(root_seed, dataset, category)
    rng = np.random.default_rng(cat_seed)
    probs = np.full(n_imgs, 1.0 / float(n_imgs), dtype=np.float64)
    weights = rng.multinomial(n_imgs, probs, size=n_resamples).astype(np.float64)

    small_by_tag: dict[str, np.ndarray] = {}
    small_region_count = 0
    for tag, raw_maps in maps_by_tag.items():
        maps_f32 = np.asarray(raw_maps, dtype=np.float32)
        maps_eval = maps_f32[v_loc] if not v_loc.all() else maps_f32
        bg_c, tot_b, ov_r, rc, sm_cnt = _fast_small_q25_aupro_curve_per_image(
            masks_eval, maps_eval, fpr_cap=fpr_cap, n_bins=n_bins
        )
        small_region_count = sm_cnt
        small_by_tag[tag] = _integrate_pro_batch(bg_c, tot_b, ov_r, rc, weights, fpr_cap=fpr_cap)

    deltas: dict[str, np.ndarray] = {}
    for c in contrasts:
        cname, ta, tb = c["name"], c["tag_a"], c["tag_b"]
        if ta in small_by_tag and tb in small_by_tag:
            deltas[cname] = 100.0 * (small_by_tag[ta] - small_by_tag[tb])

    return {
        "dataset": dataset,
        "category": category,
        "n_valid_loc_images": n_imgs,
        "small_q25_region_count": int(small_region_count),
        "deltas": deltas,
    }


def _verdict_050(lo: float, hi: float) -> str:
    if lo > EQ_MARGIN_PP:
        return "WIN"
    if hi < -EQ_MARGIN_PP:
        return "LOSS"
    if lo >= -EQ_MARGIN_PP and hi <= EQ_MARGIN_PP:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def _aggregate_single_dataset_bootstrap(
    per_cat_deltas: dict[str, dict[str, np.ndarray]],
    contrasts: list[dict[str, str]],
    obs_by_contrast: dict[str, float],
    *,
    dataset_label: str,
    metric_label: str,
    eligible_regions_total: int | None = None,
) -> list[dict[str, Any]]:
    """Macro-average paired bootstrap replicate vectors across categories within one dataset/subset."""
    out: list[dict[str, Any]] = []
    cats = sorted(per_cat_deltas.keys())
    for c in contrasts:
        cname = c["name"]
        vecs = [per_cat_deltas[cat][cname] for cat in cats if cname in per_cat_deltas[cat]]
        if not vecs:
            continue
        mat = np.stack(vecs, axis=0)  # (n_cats, B)
        macro = np.nanmean(mat, axis=0)
        fin = macro[np.isfinite(macro)]
        boot_mean = float(np.mean(fin))
        lo = float(np.percentile(fin, 2.5))
        hi = float(np.percentile(fin, 97.5))
        obs = float(obs_by_contrast.get(cname, float("nan")))
        row = {
            "dataset": dataset_label,
            "metric": metric_label,
            "contrast": cname,
            "tag_a": c["tag_a"],
            "tag_b": c["tag_b"],
            "role": c.get("role", "exploratory"),
            "n_classes": len(vecs),
            "n_resamples": int(fin.size),
            "obs_delta_pp": obs,
            "boot_mean_pp": boot_mean,
            "boot_shift_pp": boot_mean - obs if math.isfinite(obs) else float("nan"),
            "ci95_low_pp": lo,
            "ci95_high_pp": hi,
            "verdict_050": _verdict_050(lo, hi),
        }
        if eligible_regions_total is not None:
            row["eligible_small_q25_regions_total"] = int(eligible_regions_total)
        out.append(row)
    return out


# =====================================================================
# MODE 1: Dev-27 Tight RP-PCA Control (batch_size=8, Stage 8 parity)
# =====================================================================

def run_dev27_rp_pca(
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    s5_dir = out_dir / "session5_stage8c_patch"
    s5_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = s5_dir / "dev27_maps_cache"
    maps_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session5_stage8c_dev27")

    from sc203_bplus.datasets_extra import load_locked_manifest_split
    from sc203_bplus.features import load_dinov2_encoder
    from sc203_bplus.runners.stage8_paper_closure import (
        DEV_PAIRS,
        _extract_split_tokens,
        _metric_row_base,
        _run_dev27_equal_macro_bootstrap,
        _write_csv,
        _write_json,
    )

    rt_fp = get_runtime_fingerprint()
    encoder = load_dinov2_encoder("b14", device, max_block=8)

    all_rows: list[dict[str, Any]] = []
    map_files: dict[tuple[str, str], Path] = {}
    print(f"\n=== [STAGE 8C — DEV-27 TIGHT RP-PCA CONTROL] ({len(DEV_PAIRS)} categories, bs=8) ===", flush=True)

    for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
        uid = f"s8c_dev27__{ds}__{cat}"
        map_npz = maps_dir / f"{ds}__{cat}.npz"
        map_files[(ds, cat)] = map_npz
        kspec = {"v": 1, "protocol": STAGE8C_PROTOCOL_VERSION, "dataset": ds, "category": cat, "bs": 8}
        cached = ckpt.load(uid, kspec)
        if cached is not None and map_npz.is_file():
            all_rows.extend(cached)
            print(f"  [{idx_cat + 1:02d}/{len(DEV_PAIRS)}] RESUME {ds}/{cat}", flush=True)
            continue

        t0 = time.perf_counter()
        print(f"  [{idx_cat + 1:02d}/{len(DEV_PAIRS)}] RUN {ds}/{cat}...", flush=True)
        sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8c_dev27") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)
        bf, tf = _extract_split_tokens(
            sp["splits"]["build"]["paths"],
            sp["splits"]["test"]["paths"],
            encoder,
            device,
            sp["preprocessing"],
            tmp_mm,
            batch_size=8,
        )
        b_t = [bf["sub_392"], bf["sub_784"]]
        t_t = [tf["sub_392"], tf["sub_784"]]
        labels = sp["labels"]
        masks = sp["masks"]
        ev = ExtendedLocalization(masks).on_device(device)

        sps = [fit_pca_spectrum(t, device=device) for t in b_t]
        cov_pairs = [compute_build_cov_f64(t, device=device) for t in b_t]
        covs = [p[1] for p in cov_pairs]

        saved_maps: dict[str, np.ndarray] = {
            "masks": masks.astype(np.uint8),
            "labels": labels.astype(np.int64),
            "valid_loc": sp["valid_loc"].astype(bool),
        }
        cat_rows: list[dict[str, Any]] = []

        def _rec(
            group: str,
            arm: str,
            b_lbl: str,
            raw_b: int,
            slack_b: int,
            feas: bool,
            sc: torch.Tensor,
            mp: torch.Tensor,
            save_key: str,
            extra: dict[str, Any] | None = None,
        ) -> None:
            met = evaluate_predictions(labels, masks, sc, mp, device, evaluator=ev)
            row = _metric_row_base(ds, cat, group, arm, b_lbl, raw_b, slack_b, feas, met, extra=extra)
            cat_rows.append(row)
            saved_maps[save_key] = mp.detach().cpu().numpy().astype(np.float16)

        rp_seed_cat = STAGE8_ROOT_SEED + idx_cat
        for b_lbl in STAGE8C_BUDGETS:
            cap = int(BUDGET_CAPS[b_lbl])

            # 1) Tight RP-PCA (exact binary-search d_rp up to cap; identical seed to Stage 8 Dev-27)
            e_rpt = encode_rp_pca_bank_tight(
                b_t, budget_bytes=cap, device=device, seed=rp_seed_cat, precomputed_covs=cov_pairs
            )
            sc_rpt, mp_rpt = score_rp_pca_bank(t_t, load_rp_pca_bank(e_rpt["payload"], device), device)
            _rec(
                "rp_pca_tight",
                "rp_pca_tight_fp16",
                b_lbl,
                e_rpt["raw_bytes"],
                e_rpt["slack_bytes"],
                e_rpt["feasible"],
                sc_rpt,
                mp_rpt,
                f"rp_pca_tight_{b_lbl}",
                extra={
                    "d_rp_392": e_rpt["d_rp_per_scale"][0],
                    "d_rp_784": e_rpt["d_rp_per_scale"][1],
                    "m_392": e_rpt["m_per_scale"][0],
                    "m_784": e_rpt["m_per_scale"][1],
                    "side_392": e_rpt["sides_per_scale"][0],
                    "side_784": e_rpt["sides_per_scale"][1],
                },
            )

            # 2) Original RP-PCA (within-run sanity check vs Stage 8)
            e_rpo = encode_rp_pca_bank(b_t, budget_bytes=cap, device=device, seed=rp_seed_cat)
            sc_rpo, mp_rpo = score_rp_pca_bank(t_t, load_rp_pca_bank(e_rpo["payload"], device), device)
            _rec(
                "rp_pca_orig",
                "rp_pca_fp16",
                b_lbl,
                e_rpo["raw_bytes"],
                e_rpo["slack_bytes"],
                e_rpo["feasible"],
                sc_rpo,
                mp_rpo,
                f"rp_pca_orig_{b_lbl}",
                extra={
                    "d_rp_392": e_rpo["d_rp_per_scale"][0],
                    "d_rp_784": e_rpo["d_rp_per_scale"][1],
                },
            )

            # 3) Paired within-run SC203 comparators (S2 @64k/128k, B+ @256k)
            if b_lbl in ("64k", "128k"):
                e_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="gptq")
                sc_s2, mp_s2 = score_multiscale_bank(t_t, load_class_bank(e_s2["payload"], device), device)
                _rec(
                    "sc3b_ours",
                    "S2_gptq_int4",
                    b_lbl,
                    e_s2["raw_bytes"],
                    e_s2["slack_bytes"],
                    e_s2["feasible"],
                    sc_s2,
                    mp_s2,
                    f"S2_{b_lbl}",
                )
            if b_lbl == "256k":
                e_bp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap))
                sc_bp, mp_bp = score_multiscale_bank(t_t, load_class_bank(e_bp["payload"], device), device)
                _rec(
                    "sc3b_ours",
                    "Bplus_int8",
                    b_lbl,
                    e_bp["raw_bytes"],
                    cap - e_bp["raw_bytes"],
                    e_bp["feasible"],
                    sc_bp,
                    mp_bp,
                    "Bplus_256k",
                )

        tmp_npz = map_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, **saved_maps)
        tmp_npz.replace(map_npz)
        ckpt.save(uid, kspec, cat_rows)
        all_rows.extend(cat_rows)

        shutil.rmtree(tmp_mm, ignore_errors=True)
        del bf, tf, b_t, t_t, sps, cov_pairs, covs, saved_maps
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"         done in {time.perf_counter() - t0:.1f}s", flush=True)

    csv_path = s5_dir / "stage8c_dev27_rp_pca_tight.csv"
    _write_csv(csv_path, all_rows)

    # 10k Paired Image-Cluster Bootstrap (Dev-27 equal-dataset macro)
    boot_contrasts = [
        ("S8C_64k_S2_vs_RPPCA_Tight", "S2_64k", "rp_pca_tight_64k"),
        ("S8C_128k_S2_vs_RPPCA_Tight", "S2_128k", "rp_pca_tight_128k"),
        ("S8C_256k_Bplus_vs_RPPCA_Tight", "Bplus_256k", "rp_pca_tight_256k"),
        ("S8C_64k_RPPCA_Tight_vs_Orig", "rp_pca_tight_64k", "rp_pca_orig_64k"),
        ("S8C_128k_RPPCA_Tight_vs_Orig", "rp_pca_tight_128k", "rp_pca_orig_128k"),
        ("S8C_256k_RPPCA_Tight_vs_Orig", "rp_pca_tight_256k", "rp_pca_orig_256k"),
    ]
    boot_res = _run_dev27_equal_macro_bootstrap(
        map_files, boot_contrasts, n_resamples=n_bootstrap, seed=STAGE8_ROOT_SEED
    )

    # Stratified Class-Level Inference (BCa + sign-flip + W/T/L)
    lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {
        (r["dataset"], r["category"], r["arm"], r["budget"]): r for r in all_rows
    }
    cls_specs = [
        ("S8C_64k_S2_vs_RPPCA_Tight", ("S2_gptq_int4", "64k"), ("rp_pca_tight_fp16", "64k")),
        ("S8C_128k_S2_vs_RPPCA_Tight", ("S2_gptq_int4", "128k"), ("rp_pca_tight_fp16", "128k")),
        ("S8C_256k_Bplus_vs_RPPCA_Tight", ("Bplus_int8", "256k"), ("rp_pca_tight_fp16", "256k")),
        ("S8C_64k_RPPCA_Tight_vs_Orig", ("rp_pca_tight_fp16", "64k"), ("rp_pca_fp16", "64k")),
        ("S8C_128k_RPPCA_Tight_vs_Orig", ("rp_pca_tight_fp16", "128k"), ("rp_pca_fp16", "128k")),
        ("S8C_256k_RPPCA_Tight_vs_Orig", ("rp_pca_tight_fp16", "256k"), ("rp_pca_fp16", "256k")),
    ]
    class_stats: list[dict[str, Any]] = []
    for cname, (aa, ba), (ab, bb) in cls_specs:
        for metric_col in ("aupro_05_pct", "small_aupro_05_pct", "pixel_ap_pct"):
            mv_d: dict[str, float] = {}
            vi_d: dict[str, float] = {}
            for ds, cat in DEV_PAIRS:
                ra = lookup.get((ds, cat, aa, ba))
                rb = lookup.get((ds, cat, ab, bb))
                if ra is None or rb is None:
                    continue
                d_val = float(ra[metric_col]) - float(rb[metric_col])
                if ds == "mvtec_ad":
                    mv_d[f"{ds}/{cat}"] = d_val
                else:
                    vi_d[f"{ds}/{cat}"] = d_val
            det_off = int(sha256(f"{cname}:{metric_col}".encode("utf-8")).hexdigest()[:8], 16) % 100000
            res = stratified_class_level_inference(
                {"mvtec_ad": mv_d, "visa": vi_d},
                stratum_weights={"mvtec_ad": 0.5, "visa": 0.5},
                n_resamples=n_bootstrap,
                seed=STAGE8_ROOT_SEED + det_off,
            )
            res.update({"contrast": cname, "metric": metric_col, "arm_a": aa, "budget_a": ba, "arm_b": ab, "budget_b": bb})
            class_stats.append(res)

    # Aggregate byte & metric summary per (arm, budget)
    by_ab: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for r in all_rows:
        by_ab.setdefault((r["arm"], r["budget"]), {"mvtec_ad": [], "visa": []})[r["dataset"]].append(r)

    summary_arms: dict[str, Any] = {}
    for (arm, bud), d in sorted(by_ab.items()):
        mr, vr = d["mvtec_ad"], d["visa"]
        ar = mr + vr
        def _eq(col: str) -> float:
            return 0.5 * (
                float(np.mean([float(x[col]) for x in mr]))
                + float(np.mean([float(x[col]) for x in vr]))
            )
        summary_arms[f"{arm}__{bud}"] = {
            "arm": arm,
            "budget": bud,
            "n_mvtec": len(mr),
            "n_visa": len(vr),
            "all_feasible": all(bool(x["feasible"]) for x in ar),
            "mean_bytes_eq": _eq("raw_bytes"),
            "mean_kib_eq": _eq("raw_kib"),
            "max_bytes": int(max(int(x["raw_bytes"]) for x in ar)),
            "min_slack_bytes": int(min(int(x["slack_bytes"]) for x in ar)),
            "aupro_05_eq": _eq("aupro_05_pct"),
            "aupro_05_mvtec": float(np.mean([float(x["aupro_05_pct"]) for x in mr])),
            "aupro_05_visa": float(np.mean([float(x["aupro_05_pct"]) for x in vr])),
            "small_aupro_05_eq": _eq("small_aupro_05_pct"),
            "pixel_ap_eq": _eq("pixel_ap_pct"),
            "image_auroc_eq": _eq("image_auroc_pct"),
        }

    # Attach exact obs_delta_pp & boot_shift_pp to bootstrap JSON entries
    obs_lookup = {
        "S8C_64k_S2_vs_RPPCA_Tight": summary_arms["S2_gptq_int4__64k"]["aupro_05_eq"] - summary_arms["rp_pca_tight_fp16__64k"]["aupro_05_eq"],
        "S8C_128k_S2_vs_RPPCA_Tight": summary_arms["S2_gptq_int4__128k"]["aupro_05_eq"] - summary_arms["rp_pca_tight_fp16__128k"]["aupro_05_eq"],
        "S8C_256k_Bplus_vs_RPPCA_Tight": summary_arms["Bplus_int8__256k"]["aupro_05_eq"] - summary_arms["rp_pca_tight_fp16__256k"]["aupro_05_eq"],
        "S8C_64k_RPPCA_Tight_vs_Orig": summary_arms["rp_pca_tight_fp16__64k"]["aupro_05_eq"] - summary_arms["rp_pca_fp16__64k"]["aupro_05_eq"],
        "S8C_128k_RPPCA_Tight_vs_Orig": summary_arms["rp_pca_tight_fp16__128k"]["aupro_05_eq"] - summary_arms["rp_pca_fp16__128k"]["aupro_05_eq"],
        "S8C_256k_RPPCA_Tight_vs_Orig": summary_arms["rp_pca_tight_fp16__256k"]["aupro_05_eq"] - summary_arms["rp_pca_fp16__256k"]["aupro_05_eq"],
    }
    for row in boot_res:
        obs_v = float(obs_lookup[row["contrast"]])
        row["obs_delta_pp"] = obs_v
        row["boot_shift_pp"] = float(row["dev_equal_macro_mean_pp"]) - obs_v

    _write_json(s5_dir / "stage8c_dev27_rp_pca_bootstrap.json", boot_res)
    _write_json(s5_dir / "stage8c_dev27_rp_pca_class_stats.json", class_stats)
    summary = {
        "protocol_version": STAGE8C_PROTOCOL_VERSION,
        "runtime": rt_fp,
        "batch_size": 8,
        "arms": summary_arms,
        "bootstrap": boot_res,
    }
    _write_json(s5_dir / "stage8c_dev27_summary.json", summary)
    print("=== [STAGE 8C DEV-27 COMPLETE] ===", flush=True)
    return summary


# =====================================================================
# MODE 2: KolektorSDD2 Tight RP-PCA Exploratory Patch (bs=8)
# =====================================================================

def run_kolektor_rp_pca(
    datasets_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    s5_dir = out_dir / "session5_stage8c_patch"
    s5_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [STAGE 8C — KOLEKTORSDD2 TIGHT RP-PCA PATCH] ===", flush=True)

    from sc203_bplus.features import load_dinov2_encoder
    from sc203_bplus.runners.stage8_paper_closure import (
        _extract_split_tokens,
        _metric_row_base,
        _write_csv,
        _write_json,
    )

    kol_dir = ensure_kolektorsdd2(datasets_dir, delete_archive=True)
    sp = load_kolektorsdd2_split(kol_dir, max_build=128, seed=STAGE8_ROOT_SEED)
    encoder = load_dinov2_encoder("b14", device, max_block=8)

    tmp_mm = Path("/content/tmp_stage8c_kolektor")
    shutil.rmtree(tmp_mm, ignore_errors=True)
    bf, tf = _extract_split_tokens(sp["build_paths"], sp["test_paths"], encoder, device, "full-frame", tmp_mm, batch_size=8)
    b_t = [bf["sub_392"], bf["sub_784"]]
    t_t = [tf["sub_392"], tf["sub_784"]]
    sps = [fit_pca_spectrum(t, device=device) for t in b_t]
    cov_pairs = [compute_build_cov_f64(t, device=device) for t in b_t]
    covs = [p[1] for p in cov_pairs]

    labels = sp["test_labels"]
    masks = sp["test_masks"]
    ev = ExtendedLocalization(masks).on_device(device)

    rows: list[dict[str, Any]] = []
    maps_by_tag: dict[str, np.ndarray] = {}

    def _eval(group: str, arm: str, b_lbl: str, rb: int, sb: int, feas: bool, sc: torch.Tensor, mp: torch.Tensor, tag: str, extra: dict[str, Any] | None = None) -> None:
        met = evaluate_predictions(labels, masks, sc, mp, device, evaluator=ev)
        rows.append(_metric_row_base("kolektorsdd2", "surface", group, arm, b_lbl, rb, sb, feas, met, extra=extra))
        maps_by_tag[tag] = mp.detach().cpu().numpy().astype(np.float32)

    e_fp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))
    sc, mp = score_multiscale_bank(t_t, load_class_bank(e_fp["payload"], device), device)
    _eval("sc3b_ref", "top_fp16", "full", e_fp["raw_bytes"], 0, True, sc, mp, "top_fp16_full")

    for b_lbl in STAGE8C_BUDGETS:
        cap = int(BUDGET_CAPS[b_lbl])
        e_rpt = encode_rp_pca_bank_tight(b_t, budget_bytes=cap, device=device, precomputed_covs=cov_pairs)
        sc, mp = score_rp_pca_bank(t_t, load_rp_pca_bank(e_rpt["payload"], device), device)
        _eval(
            "rp_pca_tight", "rp_pca_tight_fp16", b_lbl,
            e_rpt["raw_bytes"], e_rpt["slack_bytes"], e_rpt["feasible"], sc, mp, f"rp_pca_tight_{b_lbl}",
            extra={"d_rp_392": e_rpt["d_rp_per_scale"][0], "d_rp_784": e_rpt["d_rp_per_scale"][1]},
        )
        if b_lbl in ("64k", "128k"):
            e_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="gptq")
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_s2["payload"], device), device)
            _eval("sc3b_ours", "S2_gptq_int4", b_lbl, e_s2["raw_bytes"], e_s2["slack_bytes"], e_s2["feasible"], sc, mp, f"S2_{b_lbl}")
        if b_lbl == "256k":
            e_bp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap))
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_bp["payload"], device), device)
            _eval("sc3b_ours", "Bplus_int8", b_lbl, e_bp["raw_bytes"], cap - e_bp["raw_bytes"], e_bp["feasible"], sc, mp, "Bplus_256k")

    _write_csv(s5_dir / "stage8c_kolektor_rp_pca_tight.csv", rows)

    contrasts = [
        {"name": "KOL_64k_S2_vs_RPPCA_Tight", "tag_a": "S2_64k", "tag_b": "rp_pca_tight_64k", "role": "exploratory_patch"},
        {"name": "KOL_128k_S2_vs_RPPCA_Tight", "tag_a": "S2_128k", "tag_b": "rp_pca_tight_128k", "role": "exploratory_patch"},
        {"name": "KOL_256k_Bplus_vs_RPPCA_Tight", "tag_a": "Bplus_256k", "tag_b": "rp_pca_tight_256k", "role": "exploratory_patch"},
        {"name": "KOL_64k_S2_vs_topFP16_small", "tag_a": "S2_64k", "tag_b": "top_fp16_full", "role": "prespecified_small_ref"},
    ]
    all_bv = compute_category_bootstrap_vectors(
        "kolektorsdd2", "surface", masks, labels, maps_by_tag, contrasts[:3],
        n_resamples=n_bootstrap, root_seed=STAGE8_ROOT_SEED,
    )
    sm_bv = compute_category_small_aupro_bootstrap_vectors(
        "kolektorsdd2", "surface", masks, labels, maps_by_tag, [contrasts[3]],
        n_resamples=n_bootstrap, root_seed=STAGE8_ROOT_SEED,
    )

    row_by_tag = {
        f"{r['arm']}__{r['budget']}": r for r in rows
    }
    obs_all = {
        "KOL_64k_S2_vs_RPPCA_Tight": float(row_by_tag["S2_gptq_int4__64k"]["aupro_05_pct"]) - float(row_by_tag["rp_pca_tight_fp16__64k"]["aupro_05_pct"]),
        "KOL_128k_S2_vs_RPPCA_Tight": float(row_by_tag["S2_gptq_int4__128k"]["aupro_05_pct"]) - float(row_by_tag["rp_pca_tight_fp16__128k"]["aupro_05_pct"]),
        "KOL_256k_Bplus_vs_RPPCA_Tight": float(row_by_tag["Bplus_int8__256k"]["aupro_05_pct"]) - float(row_by_tag["rp_pca_tight_fp16__256k"]["aupro_05_pct"]),
    }
    obs_sm = {
        "KOL_64k_S2_vs_topFP16_small": float(row_by_tag["S2_gptq_int4__64k"]["small_aupro_05_pct"]) - float(row_by_tag["top_fp16__full"]["small_aupro_05_pct"]),
    }
    boot_out = (
        _aggregate_single_dataset_bootstrap({"surface": all_bv["deltas"]}, contrasts[:3], obs_all, dataset_label="kolektorsdd2", metric_label="aupro_05_pct")
        + _aggregate_single_dataset_bootstrap(
            {"surface": sm_bv["deltas"]}, [contrasts[3]], obs_sm,
            dataset_label="kolektorsdd2", metric_label="small_aupro_05_pct",
            eligible_regions_total=sm_bv["small_q25_region_count"],
        )
    )
    _write_json(s5_dir / "stage8c_kolektor_rp_pca_bootstrap.json", {
        "protocol_version": STAGE8C_PROTOCOL_VERSION,
        "split_digest": sp["split_digest"],
        "note": "Exploratory post-patch evaluation outside the original K=3 Kolektor confirmatory family.",
        "contrasts": boot_out,
    })

    shutil.rmtree(tmp_mm, ignore_errors=True)
    del bf, tf, b_t, t_t, sps, cov_pairs, covs, maps_by_tag
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("=== [STAGE 8C KOLEKTORSDD2 COMPLETE] ===", flush=True)
    return {"n_rows": len(rows), "contrasts": boot_out}


# =====================================================================
# MODE 3: External Single-Pass Patch (MPDD, LOCO, AD2 public, bs=4)
#         -> Tight RP-PCA + top_fp16_full Small-AUPRO@5% ref + bootstrap
# =====================================================================

def run_external_patch(
    drive_out: Path,
    datasets_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    s5_dir = out_dir / "session5_stage8c_patch"
    s5_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session5_stage8c_external")
    boot_dir = s5_dir / "external_boot_vecs"
    boot_dir.mkdir(parents=True, exist_ok=True)

    from sc203_bplus.features import load_dinov2_encoder
    from sc203_bplus.runners.stage8_paper_closure import (
        _extract_split_tokens,
        _metric_row_base,
        _write_csv,
        _write_json,
    )

    rt_fp = get_runtime_fingerprint()
    encoder = load_dinov2_encoder("b14", device, max_block=8)

    all_rows: list[dict[str, Any]] = []
    # Collect per-(ds, subset) bootstrap vectors
    all_reg_vecs: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {}
    sm_reg_vecs: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {}
    sm_reg_counts: dict[tuple[str, str], int] = {}

    prespec_contrasts = [
        {"name": "EXT_64k_S2_vs_topFP16", "tag_a": "S2_64k", "tag_b": "top_fp16_full", "role": "prespecified_small_retention"},
        {"name": "EXT_full_S2_vs_topFP16", "tag_a": "S2_full", "tag_b": "top_fp16_full", "role": "prespecified_small_retention"},
        {"name": "EXT_64k_S2_vs_RPPCA_Tight", "tag_a": "S2_64k", "tag_b": "rp_pca_tight_64k", "role": "exploratory_rppca_control"},
        {"name": "EXT_256k_Bplus_vs_RPPCA_Tight", "tag_a": "Bplus_256k", "tag_b": "rp_pca_tight_256k", "role": "exploratory_rppca_control"},
    ]

    print("\n=== [STAGE 8C — EXTERNAL PATCH: top_fp16_full Small-AUPRO + Tight RP-PCA (bs=4)] ===", flush=True)

    for ds_name in ("mpdd", "mvtec_loco", "mvtec_ad2"):
        ds_dir = ensure_dataset(ds_name, datasets_dir, delete_archive=True)
        for cat in DATASET_SOURCES[ds_name]["categories"]:
            uid = f"s8c_ext__{ds_name}__{cat}"
            kspec = {"v": 1, "protocol": STAGE8C_PROTOCOL_VERSION, "dataset": ds_name, "category": cat, "bs": 4, "B": int(n_bootstrap)}
            bvec_npz = boot_dir / f"{ds_name}__{cat}.npz"
            cached = ckpt.load(uid, kspec)
            if cached is not None and bvec_npz.is_file():
                all_rows.extend(cached["rows"])
                z = np.load(bvec_npz)
                for sub_name, sm_cnt in cached["small_q25_counts"].items():
                    key = (ds_name, sub_name)
                    sm_reg_counts[key] = sm_reg_counts.get(key, 0) + int(sm_cnt)
                    for c in prespec_contrasts:
                        cn = c["name"]
                        ka = f"all__{sub_name}__{cn}"
                        ks = f"small__{sub_name}__{cn}"
                        if ka in z:
                            all_reg_vecs.setdefault(key, {}).setdefault(cat, {})[cn] = z[ka]
                        if ks in z:
                            sm_reg_vecs.setdefault(key, {}).setdefault(cat, {})[cn] = z[ks]
                print(f"  [EXT] RESUME {ds_name}/{cat}", flush=True)
                continue

            t0 = time.perf_counter()
            print(f"  [EXT] RUN {ds_name}/{cat}...", flush=True)
            if ds_name == "mpdd":
                mpdd_m = resolve_mpdd_locked_manifest(drive_out, cat)
                sp = load_mpdd_split(ds_dir, cat, mpdd_m.parent)
                build_paths = sp["splits"]["build"]["paths"]
                test_paths = sp["splits"]["test"]["paths"]
                subset_masks: list[tuple[str, np.ndarray]] = [("all", np.ones(len(test_paths), dtype=bool))]
            elif ds_name == "mvtec_loco":
                sp = load_mvtec_loco_split(ds_dir, cat)
                build_paths = sp["splits"]["build"]["paths"]
                test_paths = sp["splits"]["test"]["paths"]
                dtypes = np.asarray(sp["defect_types"])
                subset_masks = [
                    ("all", np.ones(len(dtypes), dtype=bool)),
                    ("structural", (dtypes == "good") | (dtypes == "structural_anomalies")),
                    ("logical", (dtypes == "good") | (dtypes == "logical_anomalies")),
                ]
            else:
                sp = load_mvtec_ad2_split(ds_dir, cat)
                build_paths = sp["splits"]["build"]["paths"]
                test_paths = sp["splits"]["test_public"]["paths"]
                subset_masks = [("test_public", np.ones(len(test_paths), dtype=bool))]

            tmp_mm = Path("/content/tmp_stage8c_ext") / f"{ds_name}__{cat}"
            shutil.rmtree(tmp_mm, ignore_errors=True)
            # Match Stage 7 & Stage 8 External exact batch_size=4
            bf, tf = _extract_split_tokens(build_paths, test_paths, encoder, device, "full-frame", tmp_mm, batch_size=4)
            b_t = [bf["sub_392"], bf["sub_784"]]
            t_t = [tf["sub_392"], tf["sub_784"]]
            sps = [fit_pca_spectrum(t, device=device) for t in b_t]
            cov_pairs = [compute_build_cov_f64(t, device=device) for t in b_t]
            covs = [p[1] for p in cov_pairs]

            # Build & score banks ONCE per category
            bank_outputs: list[tuple[str, str, str, int, int, bool, torch.Tensor, torch.Tensor, str, dict[str, Any]]] = []

            e_fp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_fp["payload"], device), device)
            bank_outputs.append(("sc3b_ref", "top_fp16", "full", e_fp["raw_bytes"], 0, True, sc, mp, "top_fp16_full", {}))

            e_bpf = encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_bpf["payload"], device), device)
            bank_outputs.append(("sc3b_ours", "Bplus_int8", "full", e_bpf["raw_bytes"], 0, True, sc, mp, "Bplus_full", {}))

            e_s2f = encode_stage8_subspace_bank(sps, covs, budget_bytes=None, solver="gptq")
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_s2f["payload"], device), device)
            bank_outputs.append(("sc3b_ours", "S2_gptq_int4", "full", e_s2f["raw_bytes"], 0, True, sc, mp, "S2_full", {}))

            for b_lbl in STAGE8C_BUDGETS:
                cap = int(BUDGET_CAPS[b_lbl])
                e_rpt = encode_rp_pca_bank_tight(b_t, budget_bytes=cap, device=device, precomputed_covs=cov_pairs)
                sc, mp = score_rp_pca_bank(t_t, load_rp_pca_bank(e_rpt["payload"], device), device)
                bank_outputs.append((
                    "rp_pca_tight", "rp_pca_tight_fp16", b_lbl,
                    e_rpt["raw_bytes"], e_rpt["slack_bytes"], e_rpt["feasible"], sc, mp, f"rp_pca_tight_{b_lbl}",
                    {"d_rp_392": e_rpt["d_rp_per_scale"][0], "d_rp_784": e_rpt["d_rp_per_scale"][1]},
                ))
                if b_lbl in ("64k", "128k"):
                    e_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="gptq")
                    sc, mp = score_multiscale_bank(t_t, load_class_bank(e_s2["payload"], device), device)
                    bank_outputs.append(("sc3b_ours", "S2_gptq_int4", b_lbl, e_s2["raw_bytes"], e_s2["slack_bytes"], e_s2["feasible"], sc, mp, f"S2_{b_lbl}", {}))
                if b_lbl == "256k":
                    e_bp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap))
                    sc, mp = score_multiscale_bank(t_t, load_class_bank(e_bp["payload"], device), device)
                    bank_outputs.append(("sc3b_ours", "Bplus_int8", b_lbl, e_bp["raw_bytes"], cap - e_bp["raw_bytes"], e_bp["feasible"], sc, mp, "Bplus_256k", {}))

            cat_rows: list[dict[str, Any]] = []
            bvec_dump: dict[str, np.ndarray] = {}
            sm_counts_cat: dict[str, int] = {}

            for sub_name, km in subset_masks:
                sub_labels = sp["labels"][km]
                sub_masks = sp["masks"][km]
                ev = ExtendedLocalization(sub_masks).on_device(device)
                sm_counts_cat[sub_name] = int(ev.small_count)
                maps_sub: dict[str, np.ndarray] = {}

                for group, arm_n, b_lbl, rb, sb, feas, sc, mp, tag, extra in bank_outputs:
                    idx_sc = torch.as_tensor(km, device=sc.device)
                    idx_mp = torch.as_tensor(km, device=mp.device)
                    sc_s = sc[idx_sc]
                    mp_s = mp[idx_mp]
                    met = evaluate_predictions(sub_labels, sub_masks, sc_s, mp_s, device, evaluator=ev)
                    row_extra = dict(extra)
                    row_extra.update({
                        "subset": sub_name,
                        "region_count": int(ev.region_count),
                        "small_q25_count": int(ev.small_count),
                        "small_frac_count": int(ev.small_frac_count),
                    })
                    cat_rows.append(_metric_row_base(ds_name, cat, group, arm_n, b_lbl, rb, sb, feas, met, extra=row_extra))
                    if tag in ("top_fp16_full", "S2_64k", "S2_full", "Bplus_256k", "rp_pca_tight_64k", "rp_pca_tight_256k"):
                        maps_sub[tag] = mp_s.detach().cpu().numpy().astype(np.float32)

                # Paired 10k bootstrap vectors for all-region AUPRO@5% and Q25 Small-AUPRO@5%
                ds_tag = f"{ds_name}_{sub_name}"
                all_bv = compute_category_bootstrap_vectors(
                    ds_tag, cat, sub_masks, sub_labels, maps_sub, prespec_contrasts,
                    n_resamples=n_bootstrap, root_seed=STAGE8_ROOT_SEED,
                )
                sm_bv = compute_category_small_aupro_bootstrap_vectors(
                    ds_tag, cat, sub_masks, sub_labels, maps_sub, prespec_contrasts,
                    n_resamples=n_bootstrap, root_seed=STAGE8_ROOT_SEED,
                )
                key = (ds_name, sub_name)
                sm_reg_counts[key] = sm_reg_counts.get(key, 0) + int(sm_bv["small_q25_region_count"])
                for c in prespec_contrasts:
                    cn = c["name"]
                    if cn in all_bv["deltas"]:
                        all_reg_vecs.setdefault(key, {}).setdefault(cat, {})[cn] = all_bv["deltas"][cn]
                        bvec_dump[f"all__{sub_name}__{cn}"] = all_bv["deltas"][cn].astype(np.float32)
                    if cn in sm_bv["deltas"]:
                        sm_reg_vecs.setdefault(key, {}).setdefault(cat, {})[cn] = sm_bv["deltas"][cn]
                        bvec_dump[f"small__{sub_name}__{cn}"] = sm_bv["deltas"][cn].astype(np.float32)

            tmp_b = bvec_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_b, **bvec_dump)
            tmp_b.replace(bvec_npz)
            ckpt.save(uid, kspec, {"rows": cat_rows, "small_q25_counts": sm_counts_cat})
            all_rows.extend(cat_rows)

            shutil.rmtree(tmp_mm, ignore_errors=True)
            del bf, tf, b_t, t_t, sps, cov_pairs, covs, bank_outputs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"         done in {time.perf_counter() - t0:.1f}s", flush=True)

    _write_csv(s5_dir / "stage8c_external_patch.csv", all_rows)

    # Aggregate observed means & 10k bootstrap CIs per (dataset, subset)
    by_ds_sub_arm: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in all_rows:
        by_ds_sub_arm.setdefault((r["dataset"], r["subset"], r["arm"], r["budget"]), []).append(r)

    boot_summary: list[dict[str, Any]] = []
    macro_summary: dict[str, Any] = {}
    for (ds_name, sub_name) in sorted(all_reg_vecs.keys()):
        label = f"{ds_name}/{sub_name}"
        def _m(arm: str, bud: str, col: str) -> float:
            rs = by_ds_sub_arm.get((ds_name, sub_name, arm, bud), [])
            vals = [float(x[col]) for x in rs if math.isfinite(float(x[col]))]
            return float(np.mean(vals)) if vals else float("nan")

        for arm, bud in [
            ("top_fp16", "full"), ("Bplus_int8", "full"), ("Bplus_int8", "256k"),
            ("S2_gptq_int4", "full"), ("S2_gptq_int4", "128k"), ("S2_gptq_int4", "64k"),
            ("rp_pca_tight_fp16", "64k"), ("rp_pca_tight_fp16", "128k"), ("rp_pca_tight_fp16", "256k"),
        ]:
            rs = by_ds_sub_arm.get((ds_name, sub_name, arm, bud), [])
            if not rs:
                continue
            macro_summary[f"{label}__{arm}__{bud}"] = {
                "dataset": ds_name,
                "subset": sub_name,
                "arm": arm,
                "budget": bud,
                "n_classes": len(rs),
                "all_feasible": all(bool(x["feasible"]) for x in rs),
                "mean_kib": _m(arm, bud, "raw_kib"),
                "max_bytes": int(max(int(x["raw_bytes"]) for x in rs)),
                "aupro_05_pct": _m(arm, bud, "aupro_05_pct"),
                "small_aupro_05_pct": _m(arm, bud, "small_aupro_05_pct"),
                "small_frac_aupro_05_pct": _m(arm, bud, "small_frac_aupro_05_pct"),
                "pixel_ap_pct": _m(arm, bud, "pixel_ap_pct"),
                "image_auroc_pct": _m(arm, bud, "image_auroc_pct"),
            }

        obs_all = {
            "EXT_64k_S2_vs_topFP16": _m("S2_gptq_int4", "64k", "aupro_05_pct") - _m("top_fp16", "full", "aupro_05_pct"),
            "EXT_full_S2_vs_topFP16": _m("S2_gptq_int4", "full", "aupro_05_pct") - _m("top_fp16", "full", "aupro_05_pct"),
            "EXT_64k_S2_vs_RPPCA_Tight": _m("S2_gptq_int4", "64k", "aupro_05_pct") - _m("rp_pca_tight_fp16", "64k", "aupro_05_pct"),
            "EXT_256k_Bplus_vs_RPPCA_Tight": _m("Bplus_int8", "256k", "aupro_05_pct") - _m("rp_pca_tight_fp16", "256k", "aupro_05_pct"),
        }
        obs_sm = {
            "EXT_64k_S2_vs_topFP16": _m("S2_gptq_int4", "64k", "small_aupro_05_pct") - _m("top_fp16", "full", "small_aupro_05_pct"),
            "EXT_full_S2_vs_topFP16": _m("S2_gptq_int4", "full", "small_aupro_05_pct") - _m("top_fp16", "full", "small_aupro_05_pct"),
            "EXT_64k_S2_vs_RPPCA_Tight": _m("S2_gptq_int4", "64k", "small_aupro_05_pct") - _m("rp_pca_tight_fp16", "64k", "small_aupro_05_pct"),
            "EXT_256k_Bplus_vs_RPPCA_Tight": _m("Bplus_int8", "256k", "small_aupro_05_pct") - _m("rp_pca_tight_fp16", "256k", "small_aupro_05_pct"),
        }
        boot_summary.extend(
            _aggregate_single_dataset_bootstrap(
                all_reg_vecs[(ds_name, sub_name)], prespec_contrasts, obs_all,
                dataset_label=label, metric_label="aupro_05_pct",
            )
        )
        boot_summary.extend(
            _aggregate_single_dataset_bootstrap(
                sm_reg_vecs[(ds_name, sub_name)], prespec_contrasts, obs_sm,
                dataset_label=label, metric_label="small_aupro_05_pct",
                eligible_regions_total=sm_reg_counts.get((ds_name, sub_name), 0),
            )
        )

    _write_json(s5_dir / "stage8c_external_small_aupro_bootstrap.json", boot_summary)
    ext_summary = {
        "protocol_version": STAGE8C_PROTOCOL_VERSION,
        "runtime": rt_fp,
        "batch_size": 4,
        "macro": macro_summary,
        "bootstrap": boot_summary,
    }
    _write_json(s5_dir / "stage8c_external_summary.json", ext_summary)
    print("=== [STAGE 8C EXTERNAL PATCH COMPLETE] ===", flush=True)
    return ext_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="SC203 Stage 8C Patch: Tight RP-PCA + External FP16 Small-AUPRO Reference")
    ap.add_argument("--mode", required=True, choices=("dev27_rp_pca", "kolektor_rp_pca", "external_patch", "all"))
    ap.add_argument("--drive-out", type=Path, required=True)
    ap.add_argument("--datasets-dir", type=Path, required=True)
    ap.add_argument("--manifests-dir", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=10_000)
    args = ap.parse_args()

    from sc203_bplus.runners.stage8_paper_closure import _resolve_lock_manifest, _sha256_file

    rt_fp = get_runtime_fingerprint()
    enforce_supported_runtime(rt_fp)
    lock_p = _resolve_lock_manifest(args.drive_out)
    lock_before = _sha256_file(lock_p)
    verify_stage4_core_hashes(lock_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.drive_out / "10_stage8_paper_closure"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("dev27_rp_pca", "all"):
        run_dev27_rp_pca(args.datasets_dir, args.manifests_dir, out_dir, device, n_bootstrap=args.bootstrap)
    if args.mode in ("kolektor_rp_pca", "all"):
        run_kolektor_rp_pca(args.datasets_dir, out_dir, device, n_bootstrap=args.bootstrap)
    if args.mode in ("external_patch", "all"):
        run_external_patch(args.drive_out, args.datasets_dir, out_dir, device, n_bootstrap=args.bootstrap)

    lock_after = _sha256_file(lock_p)
    assert lock_after == lock_before, "Stage 4 lock manifest changed!"
    verify_stage4_core_hashes(lock_p)
    print(f"[STAGE 8C INTEGRITY OK] mode={args.mode}, stage4_lock={lock_after[:16]}...", flush=True)


if __name__ == "__main__":
    main()
