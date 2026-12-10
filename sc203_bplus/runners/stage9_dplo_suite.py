"""Stage 9 — Direct Post-QR Leakage Optimization (S3 / DPLO) Evaluation Suite (Strictly Additive).

Implements the complete 6-stage reviewer-proof experimental protocol on top of locked `sc203_bplus`
(zero edits to Stage 4/7/8 core files, official runs on Colab NVIDIA L4 with batch_size=8):

  --mode stage9a_verify       : CPU mathematical, numerical, gradient, Naive-vs-LowRank-vs-Rank1
                                parity, SC3B bit-exactness, FP32 decoder audit, and timing benchmark.
  --mode stage9_0_ceiling     : Dev-27 quantization headroom audit (minor_fp32_same_rank vs S2/C1/B+
                                at 16k, 32k, 64k, 128k) -> auto-selects stratified Pilot8 & primary budget.
  --mode stage9b_pilot        : Pilot8 4-axis ablation suite:
                                  Axis A (Objective x Init: C1, S1, S2, Projected-S2, CD-Surrogate,
                                          DPLO-RTN, DPLO-GPTQ/S3, FP32 same-rank)
                                  Axis B (Solver: pm1 vs {-7..7}, full vs grad_topk vs random_k,
                                          sweeps 1..5, col_order, Naive vs LowRank vs Rank1 timing)
                                  Axis C (Stability: min_sigma 0/0.25/0.5/0.75, scale_policy, moment_mode)
                                  Axis D (Optional: projector-preserving alpha & robust moment mix)
                                Emits `stage9_pilot_lock.json`.
  --mode stage9c_dev27        : Full Dev-27 equal-byte evaluation (16k/32k/64k/128k/full) with
                                AtomicDriveCheckpoint, Theorem M3 build+test_normal leakage audit,
                                geometry metrics, offline/online cost profiling, 2-tier statistics
                                (10k paired image-cluster bootstrap + class BCa/sign-flip + Holm),
                                and automated Stage 9D G1-G8 gate verdicts (`stage9d_gate_verdicts.json`).
  --mode stage9c_cross_family : Cross-family & boundary stress-tests:
                                  1) CLIP ViT-B/16 (64k, 32k forced-minor: curing S2 sigma_min collapse)
                                  2) WideResNet-50-2 (64k forced-minor: closing 2.19x residual leakage)
                                  3) DINOv2 block groups (early 1..4, mid 5..8, late 8..11)
                                  4) Low-N_build covariance overfitting stress test (N=8,16,32,full)
  --mode stage9e_external     : Locked frozen external validation (MPDD 6L, MVTec LOCO 5L,
                                MVTec AD 2 test_public 8L, KolektorSDD2 with pre/post SHA-256 locks).
                                Requires GO verdict in `stage9_lock_manifest.json` (unless --force-exploratory).
"""

from __future__ import annotations

import argparse
import csv
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from typing import Any

import numpy as np
import torch

from ..checkpointing import AtomicDriveCheckpoint
from ..datasets_extra import (
    DATASET_SOURCES,
    load_locked_manifest_split,
    load_mpdd_split,
    load_mvtec_ad2_split,
    load_mvtec_loco_split,
)
from ..metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from ..stage8_mechanisms import (
    compute_post_qr_leakage_and_bound,
    compute_second_moment_about_mu_f64,
    encode_stage8_subspace_bank,
    ensure_kolektorsdd2,
    load_kolektorsdd2_split,
    stratified_class_level_inference,
)
from ..stage9_dplo import (
    DPLOConfig,
    audit_dplo_decoder_parity,
    build_rotated_moment,
    compute_continuous_gradient,
    compute_exact_gram_objective,
    compute_exact_qr_objective,
    compute_scaled_conditioning,
    compute_second_moment_fp16_parallel_axis,
    compute_subspace_geometry_metrics,
    encode_stage9_dplo_bank,
    refine_int4_cd_surrogate,
    refine_int4_dplo,
    unpack_signed_int4_codes,
)
from ..subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
    deserialize_class_bank,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
    select_basis,
)
from .stage7_v3_optim import (
    S2_GAMMA,
    _reconstruct_pre_qr_basis_from_sc3b,
    compute_build_cov_f64,
    enforce_supported_runtime,
    get_runtime_fingerprint,
    resolve_mpdd_locked_manifest,
    verify_stage4_core_hashes,
)
from .stage8_cross_family import (
    DINO_BLOCK_GROUPS,
    compute_basis_geometry_diagnostics,
    extract_clip_vit_tokens,
    extract_dinov2_block_groups_single_pass,
    extract_wrn50_tokens,
    holm_bonferroni_adjust,
    load_clip_vit_extractor,
    load_wrn50_extractor,
)

DEV_MVTEC_CATS = list(DATASET_SOURCES["mvtec_ad"]["categories"])
DEV_VISA_CATS = list(DATASET_SOURCES["visa"]["categories"])
DEV_PAIRS: list[tuple[str, str]] = [("mvtec_ad", c) for c in DEV_MVTEC_CATS] + [("visa", c) for c in DEV_VISA_CATS]
PROFILE_PAIRS: list[tuple[str, str]] = [
    ("mvtec_ad", "bottle"),
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "screw"),
    ("visa", "candle"),
    ("visa", "pcb3"),
    ("visa", "macaroni2"),
]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def _write_json(path: Path, doc: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return sha256(raw).hexdigest()


def _metric_row_base(
    dataset: str,
    category: str,
    group: str,
    arm: str,
    budget: str,
    raw_bytes: int,
    slack_bytes: int,
    feasible: bool,
    met: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _pct(v: Any) -> float:
        return float("nan") if v is None else 100.0 * float(v)

    row: dict[str, Any] = {
        "dataset": dataset,
        "category": category,
        "group": group,
        "arm": arm,
        "budget": budget,
        "raw_bytes": int(raw_bytes),
        "raw_kib": float(raw_bytes) / 1024.0,
        "slack_bytes": int(slack_bytes),
        "feasible": int(bool(feasible)),
        "aupro_05_pct": _pct(met.get("aupro_05")),
        "aupro_30_pct": _pct(met.get("aupro_30")),
        "small_aupro_05_pct": _pct(met.get("small_aupro_05")),
        "small_frac_aupro_05_pct": _pct(met.get("small_frac_aupro_05")),
        "pixel_ap_pct": _pct(met.get("pixel_ap")),
        "pixel_auroc_pct": _pct(met.get("pixel_auroc")),
        "image_auroc_pct": _pct(met.get("image_auroc")),
    }
    if extra:
        row.update(extra)
    return row


def _lazy_stage8_helpers() -> dict[str, Any]:
    """Lazy-import timm-dependent DINOv2 helpers only when running GPU dataset modes."""
    from ..features import load_dinov2_encoder
    from .stage8_paper_closure import (
        _compute_dev27_class_level_stats,
        _extract_split_tokens,
        _resolve_lock_manifest,
        _run_dev27_equal_macro_bootstrap,
        _score_fp32_same_rank,
    )

    return {
        "load_dinov2_encoder": load_dinov2_encoder,
        "_extract_split_tokens": _extract_split_tokens,
        "_score_fp32_same_rank": _score_fp32_same_rank,
        "_run_dev27_equal_macro_bootstrap": _run_dev27_equal_macro_bootstrap,
        "_compute_dev27_class_level_stats": _compute_dev27_class_level_stats,
        "_resolve_lock_manifest": _resolve_lock_manifest,
    }

STAGE9_PROTOCOL_VERSION = "sc203-stage9-dplo-s3-2026-12"
STAGE9_OUT_SUBDIR = "12_stage9_dplo"
STAGE9_ROOT_SEED = 20309

CEILING_BUDGETS: dict[str, int] = {
    "16k": 16 * 1024,
    "32k": 32 * 1024,
    "64k": 64 * 1024,
    "128k": 128 * 1024,
}
DEV27_BUDGETS: dict[str, int | None] = {
    "16k": 16 * 1024,
    "32k": 32 * 1024,
    "64k": 64 * 1024,
    "128k": 128 * 1024,
    "full": None,
}
DEFAULT_PILOT8_PAIRS: list[tuple[str, str]] = [
    ("mvtec_ad", "bottle"),
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "screw"),
    ("mvtec_ad", "transistor"),
    ("visa", "candle"),
    ("visa", "chewinggum"),
    ("visa", "pcb3"),
    ("visa", "pcb4"),
]
LOW_NBUILD_GRID: tuple[int | None, ...] = (8, 16, 32, None)


# ---------------------------------------------------------------------------
# Helpers: Feature / Spectrum Extraction & Unified Arm Scoring
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _fit_two_scale_spectra_and_moments(
    build_tokens: list[torch.Tensor],
    test_tokens: list[torch.Tensor],
    test_labels: np.ndarray,
    device: torch.device,
) -> tuple[list[PCASpectrum], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Compute exact float64 spectra, build covariances, mus, M_build, and M_test_normal."""
    normal_mask = np.asarray(test_labels, dtype=np.int64) == 0
    spectra: list[PCASpectrum] = []
    mus_f64: list[torch.Tensor] = []
    covs_f64: list[torch.Tensor] = []
    m_build_list: list[torch.Tensor] = []
    m_test_list: list[torch.Tensor] = []
    for bt, tt in zip(build_tokens, test_tokens, strict=True):
        sp = fit_pca_spectrum(bt, device=device, ev_threshold=0.99)
        mu64, cov64 = compute_build_cov_f64(bt, device=device)
        m_b = compute_second_moment_about_mu_f64(bt, mu64, device=device)
        if np.any(normal_mask):
            tt_norm = tt[torch.as_tensor(normal_mask, dtype=torch.bool)]
            m_t = compute_second_moment_about_mu_f64(tt_norm, mu64, device=device)
        else:
            m_t = m_b.clone()
        spectra.append(sp)
        mus_f64.append(mu64)
        covs_f64.append(cov64)
        m_build_list.append(m_b.cpu())
        m_test_list.append(m_t.cpu())
    return spectra, mus_f64, covs_f64, m_build_list, m_test_list


def _evaluate_encoded_bank_full(
    *,
    enc: dict[str, Any],
    spectra: list[PCASpectrum],
    test_tokens: list[torch.Tensor],
    m_build_list: list[torch.Tensor],
    m_test_list: list[torch.Tensor],
    masks: np.ndarray,
    labels: np.ndarray,
    valid_loc: np.ndarray | None,
    device: torch.device,
    dataset: str,
    category: str,
    group: str,
    arm: str,
    budget: str,
    evaluator: ExtendedLocalization | None = None,
    s2_ref_bytes: int | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Load SC3B bank via unchanged decoder, score test tokens, and collect full 7-group metrics."""
    del valid_loc
    payload = enc["payload"]
    bank = load_class_bank(payload, device=device, true_bases=enc.get("true_bases"), compute_diagnostics=True)
    img_scores_t, maps_t = score_multiscale_bank(test_tokens, bank, device)
    ev = evaluator if evaluator is not None else ExtendedLocalization(masks).on_device(device)
    met = evaluate_predictions(labels, masks, img_scores_t, maps_t, device, evaluator=ev)
    maps_np = maps_t.detach().cpu().numpy().astype(np.float32)

    # Post-QR M3 leakage & subspace geometry aggregated across scales
    build_deltas: list[float] = []
    build_ratios: list[float] = []
    test_deltas: list[float] = []
    test_ratios: list[float] = []
    cov_shifts: list[float] = []
    m3_perps: list[float] = []
    m3_holds: list[float] = []
    sigma_mins: list[float] = []
    max_angles: list[float] = []
    proj_dists: list[float] = []
    ortho_errs: list[float] = []

    hdr_dec, scales_arrays_dec, _ = deserialize_class_bank(payload)
    pre_qr_list = [
        _reconstruct_pre_qr_basis_from_sc3b(sm, arrs)
        for sm, arrs in zip(hdr_dec["scales"], scales_arrays_dec, strict=True)
    ]
    for s_idx, (sp, hd, diag, u_pre, m_b, m_t) in enumerate(
        zip(spectra, bank["heads"], bank["diagnostics"], pre_qr_list, m_build_list, m_test_list, strict=True)
    ):
        m_c = int(hd["m"])
        dim = int(sp.dim)
        q_mat = hd["Q"].detach().cpu()
        ortho_errs.append(float(diag.get("orthonorm_fro_err", 0.0)))
        if m_c > 0 and hd["side"] == "minor":
            ret_idx = np.arange(dim - m_c, dim, dtype=np.int64)
            lk = compute_post_qr_leakage_and_bound(
                sp, ret_idx, u_pre, q_mat, m_b, m_t, device=torch.device("cpu")
            )
            build_deltas.append(lk["build_tr_delta"])
            build_ratios.append(lk["build_energy_ratio"])
            test_deltas.append(lk["test_normal_mean_delta"])
            test_ratios.append(lk["test_energy_ratio"])
            cov_shifts.append(lk["cov_shift_term"])
            m3_perps.append(lk["m3_bound_perp"])
            m3_holds.append(lk["m3_bound_holds"])
            sigma_mins.append(lk["sigma_min_pre_qr"])
            u_ref = sp.evecs[:, ret_idx]
            geom = compute_subspace_geometry_metrics(u_ref, q_mat)
            max_angles.append(geom["max_principal_angle_deg"])
            proj_dists.append(geom["projector_frob_dist"])

    scale_diags = enc.get("scale_diags") or []
    enc_ms_total = sum(float(d.get("elapsed_ms", 0.0)) for d in scale_diags)
    peak_ram = max((int(d.get("peak_ram_bytes", 0)) for d in scale_diags), default=0)
    cand_evals = sum(int(d.get("candidate_evals", 0)) for d in scale_diags)
    acc_updates = sum(int(d.get("accepted_updates", 0)) for d in scale_diags)
    rollbacks = sum(int(d.get("column_rollbacks", 0)) for d in scale_diags)
    fallbacks = sum(int(bool(d.get("global_fallback", False))) for d in scale_diags) + int(
        bool(enc.get("decoder_fallback", False))
    )
    pct_flipped = float(np.mean([float(d.get("pct_codes_flipped", 0.0)) for d in scale_diags])) if scale_diags else 0.0
    dec_audit = enc.get("decoder_audit") or {}

    extra: dict[str, Any] = {
        "cols_per_scale": ",".join(str(c) for c in enc.get("cols_per_scale", [])),
        "byte_diff_vs_s2": int(enc["raw_bytes"] - s2_ref_bytes) if s2_ref_bytes is not None else 0,
        "payload_sha256": str(enc.get("payload_sha256", "")),
        "build_tr_delta_mean": float(np.mean(build_deltas)) if build_deltas else float("nan"),
        "build_energy_ratio_mean": float(np.mean(build_ratios)) if build_ratios else float("nan"),
        "test_normal_delta_mean": float(np.mean(test_deltas)) if test_deltas else float("nan"),
        "test_energy_ratio_mean": float(np.mean(test_ratios)) if test_ratios else float("nan"),
        "cov_shift_mean": float(np.mean(cov_shifts)) if cov_shifts else float("nan"),
        "m3_bound_perp_mean": float(np.mean(m3_perps)) if m3_perps else float("nan"),
        "m3_bound_holds_all": int(all(v >= 0.5 for v in m3_holds)) if m3_holds else 1,
        "sigma_min_pre_qr_min": float(np.min(sigma_mins)) if sigma_mins else 1.0,
        "max_principal_angle_deg": float(np.max(max_angles)) if max_angles else 0.0,
        "projector_frob_dist_mean": float(np.mean(proj_dists)) if proj_dists else 0.0,
        "qr_ortho_err_max": float(np.max(ortho_errs)) if ortho_errs else 0.0,
        "decoder_obj_rel_diff_max": float(dec_audit.get("max_rel_diff", 0.0)),
        "encoding_ms": float(enc_ms_total),
        "load_ms": float(bank.get("load_ms", 0.0)),
        "peak_encoder_ram_bytes": int(peak_ram),
        "candidate_evals": int(cand_evals),
        "accepted_updates": int(acc_updates),
        "column_rollbacks": int(rollbacks),
        "fallback_count": int(fallbacks),
        "pct_codes_flipped": float(pct_flipped),
    }
    if extra_fields:
        extra.update(extra_fields)

    row = _metric_row_base(
        dataset=dataset,
        category=category,
        group=group,
        arm=arm,
        budget=budget,
        raw_bytes=int(enc["raw_bytes"]),
        slack_bytes=int(enc.get("slack_bytes", 0)),
        feasible=bool(enc.get("feasible", True)),
        met=met,
        extra=extra,
    )
    return row, maps_np


def _equal_macro_mean(rows: list[dict[str, Any]], key_col: str) -> float:
    mv = [float(r[key_col]) for r in rows if r["dataset"] == "mvtec_ad" and math.isfinite(float(r[key_col]))]
    vi = [float(r[key_col]) for r in rows if r["dataset"] == "visa" and math.isfinite(float(r[key_col]))]
    if mv and vi:
        return 0.5 * (float(np.mean(mv)) + float(np.mean(vi)))
    vals = mv + vi
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------------
# Stage 9A: Mathematical, Numerical & Decoder Parity Verification (CPU)
# ---------------------------------------------------------------------------


def run_stage9a_verify(out_dir: Path) -> dict[str, Any]:
    """Run complete Stage 9A synthetic math, solver parity, decoder parity, and timing audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: dict[str, Any] = {}
    all_passed = True

    def _record(name: str, passed: bool, detail: dict[str, Any]) -> None:
        nonlocal all_passed
        checks[name] = {"passed": bool(passed), **detail}
        if not passed:
            all_passed = False

    rng = np.random.default_rng(STAGE9_ROOT_SEED)

    # 1) Synthetic objective parity (QR vs Gram solve vs scale invariance vs right-orthogonal invariance)
    max_qr_gram_diff = 0.0
    max_scale_diff = 0.0
    max_rot_diff = 0.0
    for dim in (8, 16, 32):
        for m in (1, 2, 4):
            # Random SPD covariance with varying spectral gap & eigenvalue ties
            g = torch.as_tensor(rng.standard_normal((dim, dim)), dtype=torch.float64)
            q_e, _ = torch.linalg.qr(g)
            evals = torch.logspace(-3, 2, dim, dtype=torch.float64)
            if dim >= 8:
                evals[1] = evals[0]  # explicit eigenvalue tie
                evals[-2] = evals[-1]
            h0 = q_e @ torch.diag(evals) @ q_e.T
            h0 = 0.5 * (h0 + h0.T)

            k = torch.as_tensor(rng.integers(-7, 8, size=(dim, m)), dtype=torch.int16)
            while compute_scaled_conditioning(k, np.ones(m, dtype=np.float16))[2] < m:
                k = torch.as_tensor(rng.integers(-7, 8, size=(dim, m)), dtype=torch.int16)

            j_qr = compute_exact_qr_objective(k, h0)
            j_gram = compute_exact_gram_objective(k, h0)
            max_qr_gram_diff = max(max_qr_gram_diff, abs(j_qr - j_gram))

            scales = torch.as_tensor(rng.uniform(0.2, 3.0, size=(m,)), dtype=torch.float64)
            j_scaled = compute_exact_qr_objective(k.to(torch.float64) * scales[None, :], h0)
            max_scale_diff = max(max_scale_diff, abs(j_qr - j_scaled))

            r_mat, _ = torch.linalg.qr(torch.as_tensor(rng.standard_normal((m, m)), dtype=torch.float64))
            j_rot = compute_exact_qr_objective(k.to(torch.float64) @ r_mat, h0)
            max_rot_diff = max(max_rot_diff, abs(j_qr - j_rot))

    _record(
        "synthetic_identities_qr_gram_scale_rot",
        max_qr_gram_diff < 1e-10 and max_scale_diff < 1e-10 and max_rot_diff < 1e-10,
        {
            "max_qr_gram_diff": max_qr_gram_diff,
            "max_scale_diff": max_scale_diff,
            "max_rot_diff": max_rot_diff,
        },
    )

    # 2) Continuous gradient finite-difference check
    dim, m = 16, 4
    g = torch.as_tensor(rng.standard_normal((dim, dim)), dtype=torch.float64)
    h0 = 0.5 * (g @ g.T + (g @ g.T).T) + 0.1 * torch.eye(dim, dtype=torch.float64)
    k_cont = torch.as_tensor(rng.standard_normal((dim, m)), dtype=torch.float64)
    grad_ana = compute_continuous_gradient(k_cont, h0)
    eps = 1e-6
    grad_fd = torch.zeros_like(k_cont)
    for i in range(dim):
        for j in range(m):
            k_p = k_cont.clone()
            k_m = k_cont.clone()
            k_p[i, j] += eps
            k_m[i, j] -= eps
            grad_fd[i, j] = (compute_exact_qr_objective(k_p, h0) - compute_exact_qr_objective(k_m, h0)) / (2.0 * eps)
    grad_max_err = float((grad_ana - grad_fd).abs().max().item())
    grad_rel_err = grad_max_err / max(float(grad_fd.abs().max().item()), 1e-12)
    _record(
        "continuous_gradient_finite_diff",
        grad_rel_err < 1e-6,
        {"max_abs_err": grad_max_err, "max_rel_err": grad_rel_err},
    )

    # 3) Exact solver parity: Naive == fast_lowrank == fast_rank1 (both pm1 and full_alphabet)
    parity_max_diff = 0.0
    codes_match_all = True
    for step_mode in ("pm1", "full_alphabet"):
        for dim_t, m_t in ((12, 1), (16, 4), (24, 5)):
            a_r = torch.as_tensor(rng.standard_normal((dim_t, dim_t)), dtype=torch.float64)
            h_t = 0.5 * (a_r @ a_r.T + (a_r @ a_r.T).T) + 0.05 * torch.eye(dim_t, dtype=torch.float64)
            k_t = torch.as_tensor(rng.integers(-7, 8, size=(dim_t, m_t)), dtype=torch.int16)
            sc_t = np.full((m_t,), 0.2, dtype=np.float16)
            cfg_base = dict(
                step_mode=step_mode, cand_mode="full", col_order="natural",
                max_sweeps=2, min_sigma=0.0, scale_policy="frozen_s2", refresh_every=2, tol=1e-11,
            )
            r_naive = refine_int4_dplo(k_t, sc_t, h_t, DPLOConfig(solver_mode="naive", **cfg_base))
            r_low = refine_int4_dplo(k_t, sc_t, h_t, DPLOConfig(solver_mode="fast_lowrank", **cfg_base))
            r_r1 = refine_int4_dplo(k_t, sc_t, h_t, DPLOConfig(solver_mode="fast_rank1", **cfg_base))
            parity_max_diff = max(
                parity_max_diff,
                abs(r_naive.final_objective - r_low.final_objective),
                abs(r_naive.final_objective - r_r1.final_objective),
            )
            if not (torch.equal(r_naive.codes, r_low.codes) and torch.equal(r_naive.codes, r_r1.codes)):
                codes_match_all = False

    _record(
        "solver_parity_naive_lowrank_rank1",
        codes_match_all and parity_max_diff < 1e-10,
        {"codes_match_exact": codes_match_all, "max_obj_diff": parity_max_diff},
    )

    # 4) Parallel-axis M_fp16 exactness check
    n_tok_s, d_s = 128, 32
    x_s = torch.as_tensor(rng.standard_normal((n_tok_s, d_s)) * 2.5 + 1.3, dtype=torch.float32)
    mu64_s, cov64_s = compute_build_cov_f64(x_s)
    mu16_s = mu64_s.float().numpy().astype(np.float16)
    m_pa = compute_second_moment_fp16_parallel_axis(cov64_s, mu64_s, mu16_s, n_tok_s)
    z_dir = x_s.to(torch.float64) - torch.as_tensor(mu16_s.astype(np.float32), dtype=torch.float64)[None, :]
    m_dir = (z_dir.T @ z_dir) / float(n_tok_s)
    m_pa_err = float((m_pa - m_dir).abs().max().item())
    _record("parallel_axis_m_fp16_exact", m_pa_err < 1e-12, {"max_abs_err": m_pa_err})

    # 5) SC3B bit-exact byte parity + FP32 decoder audit + deterministic SHA-256
    d_b = 64
    toks_b = [
        torch.as_tensor(rng.standard_normal((64, 4, d_b)), dtype=torch.float32),
        torch.as_tensor(rng.standard_normal((64, 4, d_b)), dtype=torch.float32),
    ]
    specs_b = [fit_pca_spectrum(t) for t in toks_b]
    mus_b, covs_b = zip(*(compute_build_cov_f64(t) for t in toks_b))
    enc_s2 = encode_stage9_dplo_bank(
        specs_b, list(covs_b), budget_bytes=4096, side_mode="minor", init_mode="s2", refine_mode="none", mus_f64=list(mus_b)
    )
    cfg_d = DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.5)
    enc_s3_a = encode_stage9_dplo_bank(
        specs_b, list(covs_b), budget_bytes=4096, side_mode="minor", init_mode="s2", refine_mode="dplo", dplo_cfg=cfg_d, mus_f64=list(mus_b)
    )
    enc_s3_b = encode_stage9_dplo_bank(
        specs_b, list(covs_b), budget_bytes=4096, side_mode="minor", init_mode="s2", refine_mode="dplo", dplo_cfg=cfg_d, mus_f64=list(mus_b)
    )
    byte_exact = enc_s3_a["raw_bytes"] == enc_s2["raw_bytes"] and enc_s3_a["cols_per_scale"] == enc_s2["cols_per_scale"]
    det_sha = enc_s3_a["payload_sha256"] == enc_s3_b["payload_sha256"]
    dec_rel = float(enc_s3_a["decoder_audit"]["max_rel_diff"])
    _record(
        "sc3b_byte_parity_decoder_and_determinism",
        byte_exact and det_sha and dec_rel < 1e-3 and not enc_s3_a["decoder_fallback"],
        {
            "s2_bytes": enc_s2["raw_bytes"],
            "s3_bytes": enc_s3_a["raw_bytes"],
            "deterministic_sha256": det_sha,
            "decoder_max_rel_diff": dec_rel,
            "decoder_max_qr_ortho_err": float(enc_s3_a["decoder_audit"]["max_qr_ortho_err"]),
        },
    )

    # 6) Micro-benchmark at realistic SC203 dimensions (D=768, m=18 [16k] & m=40 [32k])
    bench_rows: list[dict[str, Any]] = []
    for d_bm, m_bm, label in ((768, 18, "D768_m18_16k"), (768, 40, "D768_m40_32k")):
        g_bm = torch.as_tensor(rng.standard_normal((d_bm, 128)), dtype=torch.float64)
        h_bm = (g_bm @ g_bm.T) / 128.0 + 1e-2 * torch.eye(d_bm, dtype=torch.float64)
        k_bm = torch.as_tensor(rng.integers(-7, 8, size=(d_bm, m_bm)), dtype=torch.int16)
        sc_bm = np.full((m_bm,), 0.04, dtype=np.float16)
        r_low = refine_int4_dplo(
            k_bm, sc_bm, h_bm,
            DPLOConfig(solver_mode="fast_lowrank", step_mode="full_alphabet", max_sweeps=1, min_sigma=0.5),
        )
        r_r1 = refine_int4_dplo(
            k_bm, sc_bm, h_bm,
            DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=1, min_sigma=0.5, refresh_every=16),
        )
        bench_rows.append({
            "case": label,
            "dim": d_bm,
            "m": m_bm,
            "fast_lowrank_ms": r_low.elapsed_ms,
            "fast_rank1_ms": r_r1.elapsed_ms,
            "speedup_rank1_vs_lowrank": r_low.elapsed_ms / max(r_r1.elapsed_ms, 1e-6),
            "obj_diff_rank1_vs_lowrank": abs(r_low.final_objective - r_r1.final_objective),
            "initial_obj": r_r1.initial_objective,
            "final_obj": r_r1.final_objective,
            "pct_reduction": 100.0 * (r_r1.initial_objective - r_r1.final_objective) / max(r_r1.initial_objective, 1e-12),
        })

    report = {
        "protocol_version": STAGE9_PROTOCOL_VERSION,
        "mode": "stage9a_verify",
        "all_passed": all_passed,
        "checks": checks,
        "realistic_d768_benchmark": bench_rows,
        "runtime_fingerprint": get_runtime_fingerprint(torch.device("cpu")),
    }
    _write_json(out_dir / "stage9a_verify_report.json", report)
    _write_csv(out_dir / "stage9a_d768_timing_bench.csv", bench_rows)
    if not all_passed:
        raise RuntimeError(f"Stage 9A verification failed: {[k for k, v in checks.items() if not v['passed']]}")
    return report


# ---------------------------------------------------------------------------
# Stage 9-0: Ceiling & Headroom Audit on Dev-27 (16k, 32k, 64k, 128k)
# ---------------------------------------------------------------------------


def run_stage9_0_ceiling(
    *,
    drive_out: Path,
    data_root: Path,
    manifests_root: Path,
    device: torch.device,
    batch_size: int = 8,
    categories: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Measure exact minor_fp32_same_rank quantization headroom at 16k, 32k, 64k, 128k on Dev-27."""
    out_dir = drive_out / STAGE9_OUT_SUBDIR / "stage9_0_ceiling"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(drive_out / STAGE9_OUT_SUBDIR / "checkpoints" / "stage9_0_ceiling")

    pairs = categories if categories is not None else DEV_PAIRS
    s8 = _lazy_stage8_helpers()
    encoder = s8["load_dinov2_encoder"]("b14", device, max_block=8)
    _extract_split_tokens = s8["_extract_split_tokens"]
    _score_fp32_same_rank = s8["_score_fp32_same_rank"]
    all_rows: list[dict[str, Any]] = []

    for idx_cat, (ds, cat) in enumerate(pairs):
        key = f"{ds}__{cat}"
        kspec = {"protocol": STAGE9_PROTOCOL_VERSION, "mode": "stage9_0_ceiling", "dataset": ds, "category": cat, "bs": int(batch_size), "v": 1}
        cached = ckpt.load(key, kspec)
        if cached is not None:
            print(f"  [9-0 {idx_cat+1:02d}/{len(pairs):02d}] RESUME {ds}/{cat}", flush=True)
            all_rows.extend(cached["rows"])
            continue

        t0 = perf_counter()
        print(f"  [9-0 {idx_cat+1:02d}/{len(pairs):02d}] RUN {ds}/{cat}...", flush=True)
        split = load_locked_manifest_split(manifests_root / ds / f"{cat}.json", data_root / ds)
        with tempfile.TemporaryDirectory(prefix=f"s90_{ds}_{cat}_") as td:
            bf, tf = _extract_split_tokens(
                split["splits"]["build"]["paths"], split["splits"]["test"]["paths"], encoder, device,
                split["preprocessing"], Path(td), batch_size=batch_size,
            )
            build_toks = [bf["sub_392"], bf["sub_784"]]
            test_toks = [tf["sub_392"], tf["sub_784"]]
            spectra, mus_f64, covs_f64, m_build_list, m_test_list = _fit_two_scale_spectra_and_moments(
                build_toks, test_toks, split["labels"], device
            )
            ev = ExtendedLocalization(split["masks"]).on_device(device)

            cat_rows: list[dict[str, Any]] = []
            for b_lbl, b_cap in CEILING_BUDGETS.items():
                # 1) S2 GPTQ INT4
                enc_s2 = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                    init_mode="s2", refine_mode="none", mus_f64=mus_f64,
                )
                r_s2, _ = _evaluate_encoded_bank_full(
                    enc=enc_s2, spectra=spectra, test_tokens=test_toks,
                    m_build_list=m_build_list, m_test_list=m_test_list,
                    masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                    device=device, dataset=ds, category=cat, group="ceiling",
                    arm="S2_gptq_int4", budget=b_lbl, evaluator=ev, s2_ref_bytes=enc_s2["raw_bytes"],
                )
                cat_rows.append(r_s2)

                # 2) Exact unquantized minor_fp32_same_rank matching S2's exact cols_per_scale & side
                cols_s2 = enc_s2["cols_per_scale"]
                side_s2 = enc_s2["sides_per_scale"][0] if enc_s2["sides_per_scale"] else "minor"
                img_fp32, maps_fp32 = _score_fp32_same_rank(spectra, test_toks, cols_s2, side_s2, device)
                met_fp32 = evaluate_predictions(split["labels"], split["masks"], img_fp32, maps_fp32, device, evaluator=ev)
                cat_rows.append(_metric_row_base(
                    dataset=ds, category=cat, group="ceiling", arm="minor_fp32_same_rank",
                    budget=b_lbl, raw_bytes=0, slack_bytes=0, feasible=True, met=met_fp32,
                    extra={"cols_per_scale": ",".join(str(c) for c in cols_s2)},
                ))

                # 3) C1 Left-DCT RTN INT4
                enc_c1 = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                    init_mode="rtn", refine_mode="none", mus_f64=mus_f64,
                )
                r_c1, _ = _evaluate_encoded_bank_full(
                    enc=enc_c1, spectra=spectra, test_tokens=test_toks,
                    m_build_list=m_build_list, m_test_list=m_test_list,
                    masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                    device=device, dataset=ds, category=cat, group="ceiling",
                    arm="C1_left_dct_rtn", budget=b_lbl, evaluator=ev, s2_ref_bytes=enc_s2["raw_bytes"],
                )
                cat_rows.append(r_c1)

                # 4) B+ INT8
                cfg_bplus = SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=b_cap, use_qr=True)
                enc_bp = encode_class_bank(spectra, cfg_bplus)
                r_bp, _ = _evaluate_encoded_bank_full(
                    enc=enc_bp, spectra=spectra, test_tokens=test_toks,
                    m_build_list=m_build_list, m_test_list=m_test_list,
                    masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                    device=device, dataset=ds, category=cat, group="ceiling",
                    arm="Bplus_int8", budget=b_lbl, evaluator=ev,
                )
                cat_rows.append(r_bp)
            del ev

        ckpt.save(key, kspec, {"dataset": ds, "category": cat, "rows": cat_rows})
        all_rows.extend(cat_rows)
        print(f"           done in {perf_counter() - t0:.1f}s", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(out_dir / "stage9_0_ceiling_dev27.csv", all_rows)

    # Summarize headroom per budget and select stratified Pilot8 (2 largest + 2 smallest quant-gap per dataset at 16k)
    summary_by_budget: dict[str, Any] = {}
    for b_lbl in CEILING_BUDGETS:
        r_fp32 = [r for r in all_rows if r["budget"] == b_lbl and r["arm"] == "minor_fp32_same_rank"]
        r_s2 = [r for r in all_rows if r["budget"] == b_lbl and r["arm"] == "S2_gptq_int4"]
        r_c1 = [r for r in all_rows if r["budget"] == b_lbl and r["arm"] == "C1_left_dct_rtn"]
        r_bp = [r for r in all_rows if r["budget"] == b_lbl and r["arm"] == "Bplus_int8"]
        fp32_m = _equal_macro_mean(r_fp32, "aupro_05_pct")
        s2_m = _equal_macro_mean(r_s2, "aupro_05_pct")
        c1_m = _equal_macro_mean(r_c1, "aupro_05_pct")
        bp_m = _equal_macro_mean(r_bp, "aupro_05_pct")
        summary_by_budget[b_lbl] = {
            "minor_fp32_same_rank_aupro05": fp32_m,
            "S2_gptq_int4_aupro05": s2_m,
            "C1_left_dct_rtn_aupro05": c1_m,
            "Bplus_int8_aupro05": bp_m,
            "quant_headroom_fp32_minus_s2_pp": fp32_m - s2_m,
            "s2_minus_c1_pp": s2_m - c1_m,
        }

    # Stratified Pilot8 recommendation based on 16k quantization gap
    pilot8: list[list[str]] = []
    idx_fp32 = {(r["dataset"], r["category"]): float(r["aupro_05_pct"]) for r in all_rows if r["budget"] == "16k" and r["arm"] == "minor_fp32_same_rank"}
    idx_s2 = {(r["dataset"], r["category"]): float(r["aupro_05_pct"]) for r in all_rows if r["budget"] == "16k" and r["arm"] == "S2_gptq_int4"}
    for ds_name in ("mvtec_ad", "visa"):
        gaps = sorted(
            [(idx_fp32[(ds_name, c)] - idx_s2[(ds_name, c)], c) for (d, c) in idx_s2 if d == ds_name and (d, c) in idx_fp32],
            key=lambda x: (-x[0], x[1]),
        )
        if len(gaps) >= 4:
            chosen = [gaps[0][1], gaps[1][1], gaps[-2][1], gaps[-1][1]]
            for c in chosen:
                pilot8.append([ds_name, c])

    # Auto-recommend primary budget: 16k if 32k headroom < 0.30 pp, else 32k (both reported)
    h16 = summary_by_budget["16k"]["quant_headroom_fp32_minus_s2_pp"]
    h32 = summary_by_budget["32k"]["quant_headroom_fp32_minus_s2_pp"]
    rec_primary = "32k" if (math.isfinite(h32) and h32 >= 0.40) else "16k"

    summary = {
        "protocol_version": STAGE9_PROTOCOL_VERSION,
        "mode": "stage9_0_ceiling",
        "n_categories": len(pairs),
        "headroom_by_budget": summary_by_budget,
        "recommended_primary_budget": rec_primary,
        "recommended_pilot8_pairs": pilot8 if len(pilot8) == 8 else [list(p) for p in DEFAULT_PILOT8_PAIRS],
        "runtime_fingerprint": get_runtime_fingerprint(device),
    }
    _write_json(out_dir / "stage9_0_headroom_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 9B: Pilot8 Complete 4-Axis Ablation Suite
# ---------------------------------------------------------------------------


def _build_pilot_ablation_specs(enable_axis_d: bool = False) -> list[dict[str, Any]]:
    """Construct complete 4-axis ablation matrix (A: Obj x Init, B: Solver, C: Stability, D: Optional)."""
    specs: list[dict[str, Any]] = [
        # --- Axis A: Objective x Initialization ---
        {"axis": "A_obj_init", "arm": "C1_rtn", "init": "rtn", "refine": "none", "cfg": DPLOConfig()},
        {"axis": "A_obj_init", "arm": "S1_mseclip", "init": "s1", "refine": "none", "cfg": DPLOConfig()},
        {"axis": "A_obj_init", "arm": "S2_gptq", "init": "s2", "refine": "none", "cfg": DPLOConfig()},
        {"axis": "A_obj_init", "arm": "Projected_S2", "init": "projected_s2", "refine": "none", "cfg": DPLOConfig()},
        {"axis": "A_obj_init", "arm": "CD_Surrogate", "init": "s2", "refine": "cd_surrogate",
         "cfg": DPLOConfig(step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50)},
        {"axis": "A_obj_init", "arm": "DPLO_RTN", "init": "rtn", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50)},
        {"axis": "A_obj_init", "arm": "S3_DPLO_GPTQ_sw2", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50)},
        # --- Axis B: Solver & Search Space ---
        {"axis": "B_solver", "arm": "DPLO_pm1_sw2", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="pm1", max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_sw1", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=1, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_sw3", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=3, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_sw5", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=5, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_grad_top05", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", cand_mode="grad_topk", candidate_fraction=0.05, max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_grad_top10", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", cand_mode="grad_topk", candidate_fraction=0.10, max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_grad_top25", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", cand_mode="grad_topk", candidate_fraction=0.25, max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_random_10", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", cand_mode="random_k", candidate_fraction=0.10, max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_col_reverse", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", col_order="reverse", max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_col_eigdesc", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", col_order="eigval_desc", max_sweeps=2, min_sigma=0.50)},
        {"axis": "B_solver", "arm": "DPLO_col_graddesc", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", col_order="grad_norm_desc", max_sweeps=2, min_sigma=0.50)},
        # --- Axis C: Stability, Conditioning & Scales ---
        {"axis": "C_stability", "arm": "DPLO_sigma_off", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.0)},
        {"axis": "C_stability", "arm": "DPLO_sigma_025", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.25)},
        {"axis": "C_stability", "arm": "DPLO_sigma_075", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.75)},
        {"axis": "C_stability", "arm": "DPLO_scale_unitnorm", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50, scale_policy="unit_norm_renorm")},
        {"axis": "C_stability", "arm": "DPLO_moment_fp16", "init": "s2", "refine": "dplo",
         "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50, moment_mode="second_moment_fp16")},
    ]
    if enable_axis_d:
        for alpha in (0.1, 0.5, 1.0):
            specs.append({
                "axis": "D_extensions",
                "arm": f"DPLO_proj_a{str(alpha).replace('.', '')}",
                "init": "s2",
                "refine": "dplo",
                "cfg": DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50, alpha_projector=alpha),
            })
    return specs


def run_stage9b_pilot(
    *,
    drive_out: Path,
    data_root: Path,
    manifests_root: Path,
    device: torch.device,
    batch_size: int = 8,
    enable_axis_d: bool = False,
    pilot_budgets: tuple[str, ...] = ("16k", "32k", "64k"),
) -> dict[str, Any]:
    """Run complete 4-axis ablation suite on stratified Pilot8 and emit stage9_pilot_lock.json."""
    out_dir = drive_out / STAGE9_OUT_SUBDIR / "stage9b_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(drive_out / STAGE9_OUT_SUBDIR / "checkpoints" / "stage9b_pilot")

    # Load Pilot8 selection from Stage 9-0 if available
    s90_path = drive_out / STAGE9_OUT_SUBDIR / "stage9_0_ceiling" / "stage9_0_headroom_summary.json"
    if s90_path.is_file():
        s90 = json.loads(s90_path.read_text(encoding="utf-8"))
        pilot_pairs = [(p[0], p[1]) for p in s90.get("recommended_pilot8_pairs", DEFAULT_PILOT8_PAIRS)]
        primary_budget = str(s90.get("recommended_primary_budget", "16k"))
    else:
        pilot_pairs = list(DEFAULT_PILOT8_PAIRS)
        primary_budget = "16k"

    specs = _build_pilot_ablation_specs(enable_axis_d=enable_axis_d)
    s8 = _lazy_stage8_helpers()
    encoder = s8["load_dinov2_encoder"]("b14", device, max_block=8)
    _extract_split_tokens = s8["_extract_split_tokens"]
    _score_fp32_same_rank = s8["_score_fp32_same_rank"]
    all_rows: list[dict[str, Any]] = []

    for idx_cat, (ds, cat) in enumerate(pilot_pairs):
        key = f"{ds}__{cat}"
        kspec = {"protocol": STAGE9_PROTOCOL_VERSION, "mode": "stage9b_pilot", "dataset": ds, "category": cat, "axis_d": bool(enable_axis_d), "budgets": list(pilot_budgets), "v": 1}
        cached = ckpt.load(key, kspec)
        if cached is not None:
            print(f"  [9B {idx_cat+1:02d}/{len(pilot_pairs):02d}] RESUME {ds}/{cat}", flush=True)
            all_rows.extend(cached["rows"])
            continue

        t0 = perf_counter()
        print(f"  [9B {idx_cat+1:02d}/{len(pilot_pairs):02d}] RUN {ds}/{cat}...", flush=True)
        split = load_locked_manifest_split(manifests_root / ds / f"{cat}.json", data_root / ds)
        with tempfile.TemporaryDirectory(prefix=f"s9b_{ds}_{cat}_") as td:
            bf, tf = _extract_split_tokens(
                split["splits"]["build"]["paths"], split["splits"]["test"]["paths"], encoder, device,
                split["preprocessing"], Path(td), batch_size=batch_size,
            )
            build_toks = [bf["sub_392"], bf["sub_784"]]
            test_toks = [tf["sub_392"], tf["sub_784"]]
            spectra, mus_f64, covs_f64, m_build_list, m_test_list = _fit_two_scale_spectra_and_moments(
                build_toks, test_toks, split["labels"], device
            )
            ev = ExtendedLocalization(split["masks"]).on_device(device)

            cat_rows: list[dict[str, Any]] = []
            for b_lbl in pilot_budgets:
                b_cap = CEILING_BUDGETS[b_lbl]
                enc_s2_ref = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                    init_mode="s2", refine_mode="none", mus_f64=mus_f64,
                )
                s2_bytes = int(enc_s2_ref["raw_bytes"])
                cols_s2 = enc_s2_ref["cols_per_scale"]
                side_s2 = enc_s2_ref["sides_per_scale"][0] if enc_s2_ref["sides_per_scale"] else "minor"

                # Unquantized FP32 same-rank reference
                img_fp32, maps_fp32 = _score_fp32_same_rank(spectra, test_toks, cols_s2, side_s2, device)
                met_fp32 = evaluate_predictions(split["labels"], split["masks"], img_fp32, maps_fp32, device, evaluator=ev)
                cat_rows.append(_metric_row_base(
                    dataset=ds, category=cat, group="A_obj_init", arm="minor_fp32_same_rank",
                    budget=b_lbl, raw_bytes=0, slack_bytes=0, feasible=True, met=met_fp32,
                    extra={"cols_per_scale": ",".join(str(c) for c in cols_s2)},
                ))

                for sp_cfg in specs:
                    enc = encode_stage9_dplo_bank(
                        spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                        init_mode=sp_cfg["init"], refine_mode=sp_cfg["refine"],
                        dplo_cfg=sp_cfg["cfg"], mus_f64=mus_f64,
                    )
                    row, _ = _evaluate_encoded_bank_full(
                        enc=enc, spectra=spectra, test_tokens=test_toks,
                        m_build_list=m_build_list, m_test_list=m_test_list,
                        masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                        device=device, dataset=ds, category=cat, group=sp_cfg["axis"],
                        arm=sp_cfg["arm"], budget=b_lbl, evaluator=ev, s2_ref_bytes=s2_bytes,
                    )
                    cat_rows.append(row)
            del ev

        ckpt.save(key, kspec, {"dataset": ds, "category": cat, "rows": cat_rows})
        all_rows.extend(cat_rows)
        print(f"           done in {perf_counter() - t0:.1f}s", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(out_dir / "stage9b_pilot_ablation.csv", all_rows)

    # Rank DPLO candidate arms at primary_budget to lock single S3_locked configuration
    dplo_candidates = [sp for sp in specs if sp["refine"] == "dplo" and sp["init"] == "s2"]
    summary_rows: list[dict[str, Any]] = []
    best_arm = dplo_candidates[0]
    best_score = -1e9
    for sp_cfg in specs:
        arm = sp_cfg["arm"]
        for b_lbl in pilot_budgets:
            sub = [r for r in all_rows if r["arm"] == arm and r["budget"] == b_lbl]
            if not sub:
                continue
            aupro = _equal_macro_mean(sub, "aupro_05_pct")
            sp5 = _equal_macro_mean(sub, "small_aupro_05_pct")
            ap = _equal_macro_mean(sub, "pixel_ap_pct")
            t_rat = _equal_macro_mean(sub, "test_energy_ratio_mean")
            b_rat = _equal_macro_mean(sub, "build_energy_ratio_mean")
            enc_p95 = float(np.percentile([float(r["encoding_ms"]) for r in sub], 95))
            fb_cnt = sum(int(r["fallback_count"]) for r in sub)
            summary_rows.append({
                "axis": sp_cfg["axis"],
                "arm": arm,
                "budget": b_lbl,
                "aupro_05_pct": aupro,
                "small_aupro_05_pct": sp5,
                "pixel_ap_pct": ap,
                "build_energy_ratio": b_rat,
                "test_energy_ratio": t_rat,
                "encoding_ms_p95": enc_p95,
                "fallback_total": fb_cnt,
            })
            if b_lbl == primary_budget and sp_cfg in dplo_candidates and fb_cnt == 0 and enc_p95 <= 30_000.0:
                if aupro > best_score:
                    best_score = aupro
                    best_arm = sp_cfg

    _write_csv(out_dir / "stage9b_pilot_summary.csv", summary_rows)

    lock_doc = {
        "protocol_version": STAGE9_PROTOCOL_VERSION,
        "primary_budget": primary_budget,
        "selected_arm": best_arm["arm"],
        "selected_init_mode": best_arm["init"],
        "selected_refine_mode": best_arm["refine"],
        "selected_dplo_config": best_arm["cfg"].to_dict(),
        "pilot_pairs": [list(p) for p in pilot_pairs],
        "runtime_fingerprint": get_runtime_fingerprint(device),
    }
    _write_json(out_dir / "stage9_pilot_lock.json", lock_doc)
    return lock_doc


# ---------------------------------------------------------------------------
# Stage 9C + 9D: Full Dev-27 Evaluation, Mechanism Audit & G1-G8 Gates
# ---------------------------------------------------------------------------


def _evaluate_stage9d_gates(
    *,
    dev_rows: list[dict[str, Any]],
    boot_results: list[dict[str, Any]],
    class_stats: list[dict[str, Any]],
    primary_budget: str,
    min_sigma_gate: float,
    max_p95_encode_ms: float = 15_000.0,
) -> dict[str, Any]:
    """Evaluate pre-locked Stage 9D G1-G8 promotion gates and emit GO / MECHANISM ONLY / NO-GO."""
    s3_pri = [r for r in dev_rows if r["arm"] == "S3_DPLO_locked" and r["budget"] == primary_budget]
    s2_pri = [r for r in dev_rows if r["arm"] == "S2_gptq_int4" and r["budget"] == primary_budget]

    g1_bytes = all(int(r["feasible"]) == 1 and int(r["byte_diff_vs_s2"]) == 0 for r in s3_pri)
    g2_correct = all(
        int(r["m3_bound_holds_all"]) == 1 and float(r["decoder_obj_rel_diff_max"]) <= 1e-3 and math.isfinite(float(r["aupro_05_pct"]))
        for r in s3_pri
    )
    g3_cond = all(float(r["sigma_min_pre_qr_min"]) >= min_sigma_gate - 1e-6 for r in s3_pri)
    fallback_total = sum(int(r["fallback_count"]) for r in s3_pri)

    # G4: Mechanism — build leakage non-increasing & test_normal leakage improves on average
    s3_b = _equal_macro_mean(s3_pri, "build_tr_delta_mean")
    s2_b = _equal_macro_mean(s2_pri, "build_tr_delta_mean")
    s3_t = _equal_macro_mean(s3_pri, "test_normal_delta_mean")
    s2_t = _equal_macro_mean(s2_pri, "test_normal_delta_mean")
    g4_mech = (s3_b <= s2_b + 1e-9) and (s3_t < s2_t)

    # G5 & G6: Primary contrast S3 - S2 at primary_budget
    boot_idx = {b["contrast"]: b for b in boot_results}
    cls_idx = {(c["contrast"], c["metric"]): c for c in class_stats}
    pri_cname = f"PRIMARY_{primary_budget}_S3_vs_S2"
    b_pri = boot_idx.get(pri_cname, {})
    c_pri = cls_idx.get((pri_cname, "aupro_05_pct"), {})
    ci_lo = float(b_pri.get("ci95_low_pp", float("nan")))
    delta_boot = float(b_pri.get("dev_equal_macro_mean_pp", float("nan")))
    p_cls = float(c_pri.get("sign_flip_p", 1.0))

    g5_stat_win = math.isfinite(ci_lo) and (ci_lo > 0.0) and (p_cls < 0.05)
    g6_practical = math.isfinite(ci_lo) and (ci_lo > 0.50)

    # G7: Non-inferiority on Small-AUPRO & Pixel AP at primary_budget + 64k guardrail
    c_sp5 = cls_idx.get((pri_cname, "small_aupro_05_pct"), {})
    c_ap = cls_idx.get((pri_cname, "pixel_ap_pct"), {})
    b_64 = boot_idx.get("GUARD_64k_S3_vs_S2", {})
    g7_noninf = (
        float(c_sp5.get("bca_ci_low_pp", 0.0)) >= -0.20
        and float(c_ap.get("bca_ci_low_pp", 0.0)) >= -0.20
        and float(b_64.get("ci95_low_pp", 0.0)) >= -0.20
    )

    # G8: Offline encoding p95 cost
    enc_ms_vals = [float(r["encoding_ms"]) for r in s3_pri]
    enc_p50 = float(np.median(enc_ms_vals)) if enc_ms_vals else 0.0
    enc_p95 = float(np.percentile(enc_ms_vals, 95)) if enc_ms_vals else 0.0
    g8_cost = enc_p95 <= max_p95_encode_ms

    gates = {
        "G1_hard_byte_parity": {"pass": g1_bytes},
        "G2_math_and_decoder_correct": {"pass": g2_correct},
        "G3_conditioning_safety": {"pass": g3_cond, "fallback_total": fallback_total},
        "G4_mechanism_build_and_test_leakage": {
            "pass": g4_mech, "s3_build_delta": s3_b, "s2_build_delta": s2_b,
            "s3_test_delta": s3_t, "s2_test_delta": s2_t,
        },
        "G5_primary_stat_win": {
            "pass": g5_stat_win, "delta_boot_pp": delta_boot, "ci95_low_pp": ci_lo, "class_sign_flip_p": p_cls,
        },
        "G6_practical_superiority_050": {"pass": g6_practical, "ci95_low_pp": ci_lo},
        "G7_non_inferiority_guardrails": {"pass": g7_noninf},
        "G8_offline_cost": {"pass": g8_cost, "encoding_ms_p50": enc_p50, "encoding_ms_p95": enc_p95},
    }

    if g1_bytes and g2_correct and g3_cond and g4_mech and g5_stat_win and g7_noninf and g8_cost:
        verdict = "GO"
    elif g1_bytes and g2_correct and g3_cond and g4_mech and g7_noninf:
        verdict = "MECHANISM_ONLY"
    else:
        verdict = "NO_GO"

    return {
        "protocol_version": STAGE9_PROTOCOL_VERSION,
        "primary_budget": primary_budget,
        "verdict": verdict,
        "gates": gates,
    }


def run_stage9c_dev27(
    *,
    drive_out: Path,
    data_root: Path,
    manifests_root: Path,
    device: torch.device,
    batch_size: int = 8,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Run full Dev-27 equal-byte evaluation for locked S3/DPLO and compute Stage 9D G1-G8 verdicts."""
    out_dir = drive_out / STAGE9_OUT_SUBDIR / "stage9c_dev27"
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "paired_maps_cache"
    maps_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(drive_out / STAGE9_OUT_SUBDIR / "checkpoints" / "stage9c_dev27")

    lock_path = drive_out / STAGE9_OUT_SUBDIR / "stage9b_pilot" / "stage9_pilot_lock.json"
    if lock_path.is_file():
        lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
        primary_budget = str(lock_doc.get("primary_budget", "16k"))
        dplo_cfg = DPLOConfig(**lock_doc["selected_dplo_config"])
    else:
        primary_budget = "16k"
        dplo_cfg = DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50)

    s8 = _lazy_stage8_helpers()
    encoder = s8["load_dinov2_encoder"]("b14", device, max_block=8)
    _extract_split_tokens = s8["_extract_split_tokens"]
    _score_fp32_same_rank = s8["_score_fp32_same_rank"]
    _run_dev27_equal_macro_bootstrap = s8["_run_dev27_equal_macro_bootstrap"]
    _compute_dev27_class_level_stats = s8["_compute_dev27_class_level_stats"]
    all_rows: list[dict[str, Any]] = []
    map_files: dict[tuple[str, str], Path] = {}

    for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
        key = f"{ds}__{cat}"
        kspec = {"protocol": STAGE9_PROTOCOL_VERSION, "mode": "stage9c_dev27", "dataset": ds, "category": cat, "cfg": dplo_cfg.to_dict(), "v": 1}
        map_path = maps_dir / f"{key}.npz"
        cached = ckpt.load(key, kspec)
        if cached is not None and map_path.is_file():
            print(f"  [9C {idx_cat+1:02d}/27] RESUME {ds}/{cat}", flush=True)
            all_rows.extend(cached["rows"])
            map_files[(ds, cat)] = map_path
            continue

        t0 = perf_counter()
        print(f"  [9C {idx_cat+1:02d}/27] RUN {ds}/{cat}...", flush=True)
        split = load_locked_manifest_split(manifests_root / ds / f"{cat}.json", data_root / ds)
        with tempfile.TemporaryDirectory(prefix=f"s9c_{ds}_{cat}_") as td:
            bf, tf = _extract_split_tokens(
                split["splits"]["build"]["paths"], split["splits"]["test"]["paths"], encoder, device,
                split["preprocessing"], Path(td), batch_size=batch_size,
            )
            build_toks = [bf["sub_392"], bf["sub_784"]]
            test_toks = [tf["sub_392"], tf["sub_784"]]
            spectra, mus_f64, covs_f64, m_build_list, m_test_list = _fit_two_scale_spectra_and_moments(
                build_toks, test_toks, split["labels"], device
            )
            ev = ExtendedLocalization(split["masks"]).on_device(device)

            cat_rows: list[dict[str, Any]] = []
            saved_maps: dict[str, np.ndarray] = {
                "masks": split["masks"].astype(np.uint8),
                "labels": split["labels"].astype(np.int64),
                "valid_loc": split["valid_loc"].astype(np.uint8),
            }

            for b_lbl, b_cap in DEV27_BUDGETS.items():
                # 1) S2 baseline
                enc_s2 = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                    init_mode="s2", refine_mode="none", mus_f64=mus_f64,
                )
                s2_bytes = int(enc_s2["raw_bytes"])
                r_s2, m_s2 = _evaluate_encoded_bank_full(
                    enc=enc_s2, spectra=spectra, test_tokens=test_toks,
                    m_build_list=m_build_list, m_test_list=m_test_list,
                    masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                    device=device, dataset=ds, category=cat, group="dev27",
                    arm="S2_gptq_int4", budget=b_lbl, evaluator=ev, s2_ref_bytes=s2_bytes,
                )
                cat_rows.append(r_s2)
                saved_maps[f"S2_{b_lbl}"] = m_s2

                # 2) S3 DPLO locked
                enc_s3 = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                    init_mode="s2", refine_mode="dplo", dplo_cfg=dplo_cfg, mus_f64=mus_f64,
                )
                r_s3, m_s3 = _evaluate_encoded_bank_full(
                    enc=enc_s3, spectra=spectra, test_tokens=test_toks,
                    m_build_list=m_build_list, m_test_list=m_test_list,
                    masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                    device=device, dataset=ds, category=cat, group="dev27",
                    arm="S3_DPLO_locked", budget=b_lbl, evaluator=ev, s2_ref_bytes=s2_bytes,
                )
                cat_rows.append(r_s3)
                saved_maps[f"S3_{b_lbl}"] = m_s3

                # 3) Equal-compute CD-Surrogate & DPLO-RTN & C1 at low/mid budgets
                if b_lbl in ("16k", "32k", "64k"):
                    for arm_name, init_m, ref_m in (
                        ("C1_left_dct_rtn", "rtn", "none"),
                        ("CD_Surrogate", "s2", "cd_surrogate"),
                        ("DPLO_RTN", "rtn", "dplo"),
                    ):
                        enc_a = encode_stage9_dplo_bank(
                            spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                            init_mode=init_m, refine_mode=ref_m, dplo_cfg=dplo_cfg, mus_f64=mus_f64,
                        )
                        r_a, m_a = _evaluate_encoded_bank_full(
                            enc=enc_a, spectra=spectra, test_tokens=test_toks,
                            m_build_list=m_build_list, m_test_list=m_test_list,
                            masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                            device=device, dataset=ds, category=cat, group="dev27",
                            arm=arm_name, budget=b_lbl, evaluator=ev, s2_ref_bytes=s2_bytes,
                        )
                        cat_rows.append(r_a)
                        saved_maps[f"{arm_name}_{b_lbl}"] = m_a

                    # Unquantized FP32 same-rank reference
                    cols_s2 = enc_s2["cols_per_scale"]
                    side_s2 = enc_s2["sides_per_scale"][0] if enc_s2["sides_per_scale"] else "minor"
                    img_fp32, maps_fp32 = _score_fp32_same_rank(spectra, test_toks, cols_s2, side_s2, device)
                    met_fp32 = evaluate_predictions(split["labels"], split["masks"], img_fp32, maps_fp32, device, evaluator=ev)
                    cat_rows.append(_metric_row_base(
                        dataset=ds, category=cat, group="dev27", arm="minor_fp32_same_rank",
                        budget=b_lbl, raw_bytes=0, slack_bytes=0, feasible=True, met=met_fp32,
                        extra={"cols_per_scale": ",".join(str(c) for c in cols_s2)},
                    ))
            del ev
            np.savez_compressed(map_path, **saved_maps)

        ckpt.save(key, kspec, {"dataset": ds, "category": cat, "rows": cat_rows})
        all_rows.extend(cat_rows)
        map_files[(ds, cat)] = map_path
        print(f"           done in {perf_counter() - t0:.1f}s", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(out_dir / "stage9c_dev27_per_cat.csv", all_rows)

    # 2-tier statistical inference (paired image-cluster bootstrap + class BCa/sign-flip + Holm)
    boot_contrasts = [
        (f"PRIMARY_{primary_budget}_S3_vs_S2", f"S3_{primary_budget}", f"S2_{primary_budget}"),
        (f"MECH_{primary_budget}_S3_vs_CD_Surrogate", f"S3_{primary_budget}", f"CD_Surrogate_{primary_budget}"),
        (f"MECH_{primary_budget}_S3_vs_C1", f"S3_{primary_budget}", f"C1_left_dct_rtn_{primary_budget}"),
        (f"INIT_{primary_budget}_S3_vs_DPLO_RTN", f"S3_{primary_budget}", f"DPLO_RTN_{primary_budget}"),
        ("SEC_16k_S3_vs_S2", "S3_16k", "S2_16k"),
        ("SEC_32k_S3_vs_S2", "S3_32k", "S2_32k"),
        ("GUARD_64k_S3_vs_S2", "S3_64k", "S2_64k"),
        ("GUARD_128k_S3_vs_S2", "S3_128k", "S2_128k"),
        ("GUARD_full_S3_vs_S2", "S3_full", "S2_full"),
    ]
    boot_results = _run_dev27_equal_macro_bootstrap(
        map_files, boot_contrasts, n_resamples=n_bootstrap, seed=STAGE9_ROOT_SEED
    )
    _write_json(out_dir / "stage9c_dev27_bootstrap.json", boot_results)

    cls_contrasts = [
        (f"PRIMARY_{primary_budget}_S3_vs_S2", ("S3_DPLO_locked", primary_budget), ("S2_gptq_int4", primary_budget)),
        (f"MECH_{primary_budget}_S3_vs_CD_Surrogate", ("S3_DPLO_locked", primary_budget), ("CD_Surrogate", primary_budget)),
        (f"MECH_{primary_budget}_S3_vs_C1", ("S3_DPLO_locked", primary_budget), ("C1_left_dct_rtn", primary_budget)),
        ("SEC_16k_S3_vs_S2", ("S3_DPLO_locked", "16k"), ("S2_gptq_int4", "16k")),
        ("SEC_32k_S3_vs_S2", ("S3_DPLO_locked", "32k"), ("S2_gptq_int4", "32k")),
        ("GUARD_64k_S3_vs_S2", ("S3_DPLO_locked", "64k"), ("S2_gptq_int4", "64k")),
    ]
    class_stats = _compute_dev27_class_level_stats(
        all_rows,
        cls_contrasts,
        metrics=("aupro_05_pct", "small_aupro_05_pct", "pixel_ap_pct", "image_auroc_pct"),
        n_resamples=n_bootstrap,
        seed=STAGE9_ROOT_SEED,
    )
    # Apply Holm-Bonferroni adjustment across primary/secondary AUPRO contrasts
    p_map = {c["contrast"]: float(c["sign_flip_p"]) for c in class_stats if c["metric"] == "aupro_05_pct"}
    p_holm = holm_bonferroni_adjust(p_map)
    for c in class_stats:
        if c["metric"] == "aupro_05_pct":
            c["holm_p"] = p_holm.get(c["contrast"], float(c["sign_flip_p"]))
    _write_json(out_dir / "stage9c_dev27_class_stats.json", class_stats)

    # Stage 9D automated gate evaluation
    gate_doc = _evaluate_stage9d_gates(
        dev_rows=all_rows,
        boot_results=boot_results,
        class_stats=class_stats,
        primary_budget=primary_budget,
        min_sigma_gate=dplo_cfg.min_sigma,
    )
    _write_json(out_dir / "stage9d_gate_verdicts.json", gate_doc)

    # Emit stage9_lock_manifest.json if verdict == GO (ready for Stage 9E)
    lock_manifest = {
        "protocol_version": STAGE9_PROTOCOL_VERSION,
        "verdict": gate_doc["verdict"],
        "primary_budget": primary_budget,
        "dplo_config": dplo_cfg.to_dict(),
        "stage9_dplo_sha256": _sha256_file(Path(__file__).resolve().parent.parent / "stage9_dplo.py"),
        "stage9_runner_sha256": _sha256_file(Path(__file__).resolve()),
        "runtime_fingerprint": get_runtime_fingerprint(device),
    }
    _write_json(drive_out / STAGE9_OUT_SUBDIR / "stage9_lock_manifest.json", lock_manifest)
    return gate_doc


# ---------------------------------------------------------------------------
# Stage 9C-Cross: Cross-Family (CLIP & WRN50), Block Groups & Low-N_build
# ---------------------------------------------------------------------------


def run_stage9c_cross_family(
    *,
    drive_out: Path,
    data_root: Path,
    manifests_root: Path,
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Stress-test S3/DPLO on CLIP ViT-B/16 (curing S2 sigma_min collapse), WRN50-2, and low-N_build."""
    out_dir = drive_out / STAGE9_OUT_SUBDIR / "stage9c_cross_family"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(drive_out / STAGE9_OUT_SUBDIR / "checkpoints" / "stage9c_cross_family")

    lock_path = drive_out / STAGE9_OUT_SUBDIR / "stage9b_pilot" / "stage9_pilot_lock.json"
    if lock_path.is_file():
        dplo_cfg = DPLOConfig(**json.loads(lock_path.read_text(encoding="utf-8"))["selected_dplo_config"])
    else:
        dplo_cfg = DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50)

    # 1) Cross-family single-scale backbones: CLIP ViT-B/16 (64k, 32k) & WRN50-2 (64k)
    cross_rows: list[dict[str, Any]] = []
    backbone_specs = [
        ("clip_vit_b16", ("64k", "32k")),
        ("wrn50_2", ("64k",)),
    ]
    for bb_name, b_list in backbone_specs:
        if bb_name == "clip_vit_b16":
            model, _ = load_clip_vit_extractor(device)
        else:
            model, _ = load_wrn50_extractor(device)

        for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
            ck_key = f"{bb_name}__{ds}__{cat}"
            kspec = {"protocol": STAGE9_PROTOCOL_VERSION, "mode": "stage9c_cross", "backbone": bb_name, "dataset": ds, "category": cat, "cfg": dplo_cfg.to_dict(), "v": 1}
            cached = ckpt.load(ck_key, kspec)
            if cached is not None:
                print(f"  [9C-CF {bb_name} {idx_cat+1:02d}/27] RESUME {ds}/{cat}", flush=True)
                cross_rows.extend(cached["rows"])
                continue

            print(f"  [9C-CF {bb_name} {idx_cat+1:02d}/27] RUN {ds}/{cat}...", flush=True)
            split = load_locked_manifest_split(manifests_root / ds / f"{cat}.json", data_root / ds)
            if bb_name == "clip_vit_b16":
                bt = extract_clip_vit_tokens(split["splits"]["build"]["paths"], model, device, split["preprocessing"], batch_size=batch_size)
                tt = extract_clip_vit_tokens(split["splits"]["test"]["paths"], model, device, split["preprocessing"], batch_size=batch_size)
            else:
                bt = extract_wrn50_tokens(split["splits"]["build"]["paths"], model, device, split["preprocessing"], batch_size=batch_size)
                tt = extract_wrn50_tokens(split["splits"]["test"]["paths"], model, device, split["preprocessing"], batch_size=batch_size)

            spectra, mus_f64, covs_f64, m_build_list, m_test_list = _fit_two_scale_spectra_and_moments(
                [bt], [tt], split["labels"], device
            )
            ev = ExtendedLocalization(split["masks"]).on_device(device)
            cat_rows: list[dict[str, Any]] = []
            for b_lbl in b_list:
                b_cap = CEILING_BUDGETS[b_lbl]
                enc_s2 = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="minor",
                    init_mode="s2", refine_mode="none", scale_weights=(1.0,), mus_f64=mus_f64,
                )
                s2_bytes = int(enc_s2["raw_bytes"])
                for arm_name, init_m, ref_m in (
                    ("minor_C1", "rtn", "none"),
                    ("minor_S2", "s2", "none"),
                    ("minor_CD_Surrogate", "s2", "cd_surrogate"),
                    ("minor_S3_DPLO", "s2", "dplo"),
                ):
                    enc = enc_s2 if arm_name == "minor_S2" else encode_stage9_dplo_bank(
                        spectra, covs_f64, budget_bytes=b_cap, side_mode="minor",
                        init_mode=init_m, refine_mode=ref_m, dplo_cfg=dplo_cfg,
                        scale_weights=(1.0,), mus_f64=mus_f64,
                    )
                    row, _ = _evaluate_encoded_bank_full(
                        enc=enc, spectra=spectra, test_tokens=[tt],
                        m_build_list=m_build_list, m_test_list=m_test_list,
                        masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                        device=device, dataset=ds, category=cat, group=bb_name,
                        arm=arm_name, budget=b_lbl, evaluator=ev, s2_ref_bytes=s2_bytes,
                        extra_fields={"backbone": bb_name},
                    )
                    cat_rows.append(row)
            del ev
            ckpt.save(ck_key, kspec, {"rows": cat_rows})
            cross_rows.extend(cat_rows)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(out_dir / "stage9c_cross_family_dev27.csv", cross_rows)

    # 2) Low-N_build covariance overfitting stress test on 6-class profile set
    nbuild_rows: list[dict[str, Any]] = []
    s8 = _lazy_stage8_helpers()
    encoder = s8["load_dinov2_encoder"]("b14", device, max_block=8)
    _extract_split_tokens = s8["_extract_split_tokens"]
    for idx_cat, (ds, cat) in enumerate(PROFILE_PAIRS):
        ck_key = f"low_nbuild__{ds}__{cat}"
        kspec = {"protocol": STAGE9_PROTOCOL_VERSION, "mode": "stage9c_low_nbuild", "dataset": ds, "category": cat, "cfg": dplo_cfg.to_dict(), "v": 1}
        cached = ckpt.load(ck_key, kspec)
        if cached is not None:
            print(f"  [9C-NB {idx_cat+1:02d}/{len(PROFILE_PAIRS):02d}] RESUME {ds}/{cat}", flush=True)
            nbuild_rows.extend(cached["rows"])
            continue
        print(f"  [9C-NB {idx_cat+1:02d}/{len(PROFILE_PAIRS):02d}] RUN {ds}/{cat}...", flush=True)
        split = load_locked_manifest_split(manifests_root / ds / f"{cat}.json", data_root / ds)
        with tempfile.TemporaryDirectory(prefix=f"s9nb_{ds}_{cat}_") as td:
            bf, tf = _extract_split_tokens(
                split["splits"]["build"]["paths"], split["splits"]["test"]["paths"], encoder, device,
                split["preprocessing"], Path(td), batch_size=batch_size,
            )
            test_toks = [tf["sub_392"], tf["sub_784"]]
            n_total = int(bf["sub_392"].shape[0])
            ev = ExtendedLocalization(split["masks"]).on_device(device)
            cat_rows = []
            for n_b in LOW_NBUILD_GRID:
                n_eff = n_total if (n_b is None or n_b >= n_total) else int(n_b)
                bt_sub = [bf["sub_392"][:n_eff], bf["sub_784"][:n_eff]]
                spectra, mus_f64, covs_f64, m_build_list, m_test_list = _fit_two_scale_spectra_and_moments(
                    bt_sub, test_toks, split["labels"], device
                )
                for b_lbl in ("16k", "32k"):
                    b_cap = CEILING_BUDGETS[b_lbl]
                    enc_s2 = encode_stage9_dplo_bank(
                        spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                        init_mode="s2", refine_mode="none", mus_f64=mus_f64,
                    )
                    enc_s3 = encode_stage9_dplo_bank(
                        spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                        init_mode="s2", refine_mode="dplo", dplo_cfg=dplo_cfg, mus_f64=mus_f64,
                    )
                    for arm_name, enc in (("S2_gptq_int4", enc_s2), ("S3_DPLO_locked", enc_s3)):
                        row, _ = _evaluate_encoded_bank_full(
                            enc=enc, spectra=spectra, test_tokens=test_toks,
                            m_build_list=m_build_list, m_test_list=m_test_list,
                            masks=split["masks"], labels=split["labels"], valid_loc=split["valid_loc"],
                            device=device, dataset=ds, category=cat, group="low_nbuild",
                            arm=arm_name, budget=b_lbl, evaluator=ev, s2_ref_bytes=int(enc_s2["raw_bytes"]),
                            extra_fields={"n_build": n_eff},
                        )
                        cat_rows.append(row)
            del ev
        ckpt.save(ck_key, kspec, {"rows": cat_rows})
        nbuild_rows.extend(cat_rows)

    _write_csv(out_dir / "stage9c_low_nbuild_stress.csv", nbuild_rows)
    return {
        "n_cross_rows": len(cross_rows),
        "n_low_nbuild_rows": len(nbuild_rows),
        "out_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Stage 9E: Locked Frozen External Validation (MPDD, LOCO, AD2 public, KolektorSDD2)
# ---------------------------------------------------------------------------


def run_stage9e_external(
    *,
    drive_out: Path,
    data_root: Path,
    manifests_root: Path,
    device: torch.device,
    batch_size: int = 8,
    force_exploratory: bool = False,
) -> dict[str, Any]:
    """Evaluate frozen S3_locked vs S2/C1 on MPDD, MVTec LOCO, MVTec AD 2 public, and KolektorSDD2."""
    lock_path = drive_out / STAGE9_OUT_SUBDIR / "stage9_lock_manifest.json"
    if not lock_path.is_file():
        raise RuntimeError(f"Missing Stage 9 lock manifest: {lock_path}. Run stage9c_dev27 first.")
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock_doc.get("verdict") != "GO" and not force_exploratory:
        raise RuntimeError(
            f"Stage 9E blocked: Stage 9D verdict is {lock_doc.get('verdict')!r} (requires 'GO'). "
            "Pass --force-exploratory only for non-confirmatory diagnostic analysis."
        )

    out_dir = drive_out / STAGE9_OUT_SUBDIR / "stage9e_external"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(drive_out / STAGE9_OUT_SUBDIR / "checkpoints" / "stage9e_external")
    dplo_cfg = DPLOConfig(**lock_doc["dplo_config"])
    primary_budget = str(lock_doc.get("primary_budget", "16k"))
    eval_budgets = sorted({primary_budget, "16k", "32k", "64k"}, key=lambda b: CEILING_BUDGETS[b])

    s8 = _lazy_stage8_helpers()
    encoder = s8["load_dinov2_encoder"]("b14", device, max_block=8)
    _extract_split_tokens = s8["_extract_split_tokens"]
    rows: list[dict[str, Any]] = []

    # Collect splits across MPDD, MVTec LOCO, MVTec AD 2 public, and KolektorSDD2
    external_items: list[tuple[str, str, list[Path], list[Path], np.ndarray, np.ndarray]] = []
    for cat in DATASET_SOURCES["mpdd"]["categories"]:
        try:
            mpdd_m = resolve_mpdd_locked_manifest(drive_out, cat)
            sp = load_mpdd_split(data_root / "mpdd", cat, mpdd_m.parent)
            external_items.append(("mpdd", cat, sp["splits"]["build"]["paths"], sp["splits"]["test"]["paths"], sp["masks"], sp["labels"]))
        except Exception:
            continue
    for cat in DATASET_SOURCES["mvtec_loco"]["categories"]:
        try:
            sp = load_mvtec_loco_split(data_root / "mvtec_loco", cat)
            external_items.append(("mvtec_loco", cat, sp["splits"]["build"]["paths"], sp["splits"]["test"]["paths"], sp["masks"], sp["labels"]))
        except Exception:
            continue
    for cat in DATASET_SOURCES["mvtec_ad2"]["categories"]:
        try:
            sp = load_mvtec_ad2_split(data_root / "mvtec_ad2", cat)
            external_items.append(("mvtec_ad2", cat, sp["splits"]["build"]["paths"], sp["splits"]["test_public"]["paths"], sp["masks"], sp["labels"]))
        except Exception:
            continue
    try:
        kol_root = ensure_kolektorsdd2(data_root, delete_archive=True)
        sp_k = load_kolektorsdd2_split(kol_root, max_build=128, seed=STAGE9_ROOT_SEED)
        external_items.append(("kolektorsdd2", "surface", sp_k["build_paths"], sp_k["test_paths"], sp_k["test_masks"], sp_k["test_labels"]))
    except Exception:
        pass

    for ds, cat, build_paths, test_paths, masks, labels in external_items:
        ck_key = f"{ds}__{cat}"
        kspec = {"protocol": STAGE9_PROTOCOL_VERSION, "mode": "stage9e_external", "dataset": ds, "category": cat, "cfg": dplo_cfg.to_dict(), "v": 1}
        cached = ckpt.load(ck_key, kspec)
        if cached is not None:
            print(f"  [9E] RESUME {ds}/{cat}", flush=True)
            rows.extend(cached["rows"])
            continue

        print(f"  [9E] RUN {ds}/{cat}...", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"s9e_{ds}_{cat}_") as td:
            bf, tf = _extract_split_tokens(
                build_paths, test_paths, encoder, device, "full-frame", Path(td), batch_size=batch_size,
            )
            build_toks = [bf["sub_392"], bf["sub_784"]]
            test_toks = [tf["sub_392"], tf["sub_784"]]
            spectra, mus_f64, covs_f64, m_build_list, m_test_list = _fit_two_scale_spectra_and_moments(
                build_toks, test_toks, labels, device
            )
            ev = ExtendedLocalization(masks).on_device(device)
            cat_rows: list[dict[str, Any]] = []
            for b_lbl in eval_budgets:
                b_cap = CEILING_BUDGETS[b_lbl]
                enc_s2 = encode_stage9_dplo_bank(
                    spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                    init_mode="s2", refine_mode="none", mus_f64=mus_f64,
                )
                s2_bytes = int(enc_s2["raw_bytes"])
                for arm_name, init_m, ref_m in (
                    ("C1_left_dct_rtn", "rtn", "none"),
                    ("S2_gptq_int4", "s2", "none"),
                    ("S3_DPLO_locked", "s2", "dplo"),
                ):
                    enc = enc_s2 if arm_name == "S2_gptq_int4" else encode_stage9_dplo_bank(
                        spectra, covs_f64, budget_bytes=b_cap, side_mode="adaptive",
                        init_mode=init_m, refine_mode=ref_m, dplo_cfg=dplo_cfg, mus_f64=mus_f64,
                    )
                    row, _ = _evaluate_encoded_bank_full(
                        enc=enc, spectra=spectra, test_tokens=test_toks,
                        m_build_list=m_build_list, m_test_list=m_test_list,
                        masks=masks, labels=labels, valid_loc=None,
                        device=device, dataset=ds, category=cat, group="external_frozen",
                        arm=arm_name, budget=b_lbl, evaluator=ev, s2_ref_bytes=s2_bytes,
                    )
                    cat_rows.append(row)
            del ev

        ckpt.save(ck_key, kspec, {"rows": cat_rows})
        rows.extend(cat_rows)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(out_dir / "stage9e_external_results.csv", rows)
    post_lock = {
        "protocol_version": STAGE9_PROTOCOL_VERSION,
        "exploratory_override": bool(force_exploratory),
        "n_rows": len(rows),
        "results_csv_sha256": _sha256_file(out_dir / "stage9e_external_results.csv"),
        "lock_manifest_sha256": _sha256_file(lock_path),
        "runtime_fingerprint": get_runtime_fingerprint(device),
    }
    _write_json(out_dir / "stage9e_post_lock.json", post_lock)
    return post_lock


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 9 (S3 / DPLO) SC203 Evaluation Suite")
    p.add_argument(
        "--mode",
        required=True,
        choices=(
            "stage9a_verify",
            "stage9_0_ceiling",
            "stage9b_pilot",
            "stage9c_dev27",
            "stage9c_cross_family",
            "stage9e_external",
        ),
    )
    p.add_argument("--drive-out", type=Path, default=Path("stage9_dplo_out"))
    p.add_argument("--out-dir", type=Path, default=None, help="Override output dir for stage9a_verify")
    p.add_argument("--data-root", type=Path, default=Path("/content/datasets"))
    p.add_argument("--manifests-root", type=Path, default=Path("/content/manifests"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--enable-axis-d", action="store_true")
    p.add_argument("--force-exploratory", action="store_true")
    p.add_argument("--allow-unsupported-device", action="store_true")
    p.add_argument("--skip-lock-check", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "stage9a_verify":
        target = args.out_dir if args.out_dir is not None else (args.drive_out / STAGE9_OUT_SUBDIR / "stage9a_verify")
        rep = run_stage9a_verify(target)
        print(json.dumps({"mode": "stage9a_verify", "all_passed": rep["all_passed"], "bench": rep["realistic_d768_benchmark"]}, indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp = get_runtime_fingerprint(device)
    enforce_supported_runtime(fp, allow_unsupported_device=args.allow_unsupported_device)

    if not args.skip_lock_check:
        lock_manifest = _lazy_stage8_helpers()["_resolve_lock_manifest"](args.drive_out)
        verify_stage4_core_hashes(lock_manifest)

    if args.mode == "stage9_0_ceiling":
        res = run_stage9_0_ceiling(
            drive_out=args.drive_out, data_root=args.data_root,
            manifests_root=args.manifests_root, device=device, batch_size=args.batch_size,
        )
    elif args.mode == "stage9b_pilot":
        res = run_stage9b_pilot(
            drive_out=args.drive_out, data_root=args.data_root,
            manifests_root=args.manifests_root, device=device, batch_size=args.batch_size,
            enable_axis_d=args.enable_axis_d,
        )
    elif args.mode == "stage9c_dev27":
        res = run_stage9c_dev27(
            drive_out=args.drive_out, data_root=args.data_root,
            manifests_root=args.manifests_root, device=device, batch_size=args.batch_size,
            n_bootstrap=args.n_bootstrap,
        )
    elif args.mode == "stage9c_cross_family":
        res = run_stage9c_cross_family(
            drive_out=args.drive_out, data_root=args.data_root,
            manifests_root=args.manifests_root, device=device, batch_size=args.batch_size,
        )
    elif args.mode == "stage9e_external":
        res = run_stage9e_external(
            drive_out=args.drive_out, data_root=args.data_root,
            manifests_root=args.manifests_root, device=device, batch_size=args.batch_size,
            force_exploratory=args.force_exploratory,
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
