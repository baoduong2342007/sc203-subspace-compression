"""Stage 8 — Paper Closure Suite Runner for SC203 B+ & v3/S2 (Strictly Additive).

Implements Sessions 0..4 on Colab NVIDIA L4 (zero edits to locked Stage 4 core files):
  --mode session0            : Pilot 2 classes (bottle, candle), bitwise H_0==I==C1 & H_1==S2 gate,
                               Table 8 round-trip/ADC checks, CPU audits (identity-index bootstrap,
                               dead-zone rho_dead, zlib/zstd entropy coding, Blind Small-AUPRO from cache).
  --mode session1_2          : Dev-27 single-pass per-category token extraction running BOTH Session 1
                               (Table 8 same-feature equal-byte baselines) AND Session 2 (S2 mechanism:
                               H_lambda, S1-diagH, transform x solver, test_normal post-QR leakage + M3.1,
                               tau-sweep, gamma-sweep, actorder, S1+S2, N_build nested seeds + all,
                               blur/fusion controls), plus S2 on DINOv2-S/14 & AD2 128k FP32 control.
                               Auto-locks Dev-optimal Table 8 settings into stage8_blind_lock_manifest.json.
  --mode session3_external   : Frozen Table 8 baselines + S2 on MPDD, MVTec LOCO, MVTec AD 2 test_public.
  --mode session3_ad2_private: Export & double-lock official MVTec AD 2 test_private & test_private_mixed
                               TIFF/PNG submission archive for S2 @64 KiB (ready for one-shot server upload).
  --mode session3_kolektor   : Pre-locked public holdout KolektorSDD2 with pre/post-inference SHA-256 locks
                               and 10k paired image-cluster bootstrap across S2, C1, B+ & frozen Table 8.
  --mode session4            : MVTec-15 full-frame vs center-crop GT loss audit, rule-based qualitative
                               heatmaps (including M(S2) - M(C0) diff maps), and multi-class L4 GPU + CPU
                               profiling breakdown + Multi-SKU footprint table.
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
import platform
import shutil
import tarfile
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image
import torch

from ..checkpointing import AtomicDriveCheckpoint
from ..datasets_extra import (
    DATASET_SOURCES,
    ensure_dataset,
    export_mvtec_ad2_tiff_maps,
    load_locked_manifest_split,
    load_mpdd_split,
    load_mvtec_ad2_split,
    load_mvtec_loco_split,
)
from ..features import build_transform, extract_single_pass_features, load_dinov2_encoder
from ..metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from ..stage8_baselines import (
    decode_pq_bank_vectors,
    encode_and_score_single_scale_subspace,
    encode_and_score_twoscale_fp16_subspace,
    encode_and_score_weighted_minor_lw,
    encode_coreset_int8_bank,
    encode_coreset_pq_bank,
    encode_diag_lw_bank,
    encode_full_mahalanobis_lw_bank,
    encode_mean_only_bank,
    encode_rp_pca_bank,
    fit_ledoit_wolf_cov_f64,
    greedy_kcenter_coreset_indices,
    load_coreset_bank,
    load_coreset_pq_bank,
    load_rp_pca_bank,
    score_coreset_bank,
    score_coreset_pq_bank,
    score_diag_lw_bank,
    score_full_mahalanobis_lw_bank,
    score_mean_only_bank,
    score_rp_pca_bank,
)
from ..stage8_mechanisms import (
    compute_dead_zone_stats,
    compute_mvtec_crop_loss_audit,
    compute_post_qr_leakage_and_bound,
    compute_second_moment_about_mu_f64,
    encode_stage8_subspace_bank,
    ensure_kolektorsdd2,
    entropy_coding_audit,
    identity_index_bootstrap_diagnostic,
    load_kolektorsdd2_split,
    load_mvtec_full_frame_split,
    make_spectrum_for_tau,
    score_multiscale_with_controls,
    stratified_class_level_inference,
    verify_diag_h_bitwise_gate,
)
from ..subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)
from .stage7_v3_optim import (
    S2_GAMMA,
    _reconstruct_pre_qr_basis_from_sc3b,
    compute_build_cov_f64,
    get_runtime_fingerprint,
    resolve_mpdd_locked_manifest,
    resolve_unique_artifact,
    verify_stage4_core_hashes,
)

STAGE8_PROTOCOL_VERSION = "sc203-stage8-paper-closure-2026-12"
STAGE8_OUT_SUBDIR = "10_stage8_paper_closure"
STAGE8_ROOT_SEED = 20308

BUDGET_CAPS: dict[str, int | None] = {
    "64k": 64 * 1024,
    "128k": 128 * 1024,
    "256k": 256 * 1024,
    "full": None,
}
ALL_CURVE_BUDGET_CAPS: dict[str, int | None] = {
    "16k": 16 * 1024,
    "32k": 32 * 1024,
    "64k": 64 * 1024,
    "128k": 128 * 1024,
    "256k": 256 * 1024,
    "full": None,
}
DEV_MVTEC_CATS = list(DATASET_SOURCES["mvtec_ad"]["categories"])
DEV_VISA_CATS = list(DATASET_SOURCES["visa"]["categories"])
DEV_PAIRS: list[tuple[str, str]] = [("mvtec_ad", c) for c in DEV_MVTEC_CATS] + [("visa", c) for c in DEV_VISA_CATS]
PILOT_PAIRS: list[tuple[str, str]] = [("mvtec_ad", "bottle"), ("visa", "candle")]
PROFILE_PAIRS: list[tuple[str, str]] = [
    ("mvtec_ad", "bottle"),
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "screw"),
    ("visa", "candle"),
    ("visa", "pcb3"),
    ("visa", "macaroni2"),
]

TAU_GRID = (0.90, 0.95, 0.98, 0.99, 0.995)
GAMMA_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
PQ_K_GRID = (16, 32, 64)
CORESET_FULL_MAX_PER_SCALE = 16_384


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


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


def _resolve_lock_manifest(drive_out: Path) -> Path:
    env_p = os.environ.get("SC203_STAGE4_LOCK_MANIFEST")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    return resolve_unique_artifact(
        drive_out,
        "stage4_lock_manifest.json",
        ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
    )


def _find_subdir(drive_out: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = drive_out / rel
        if p.is_dir():
            return p
    return None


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


def _extract_split_tokens(
    build_paths: list[Path],
    test_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    tmp_dir: Path,
    *,
    batch_size: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    bf = extract_single_pass_features(
        build_paths,
        encoder,
        device,
        preprocessing,
        batch_size=batch_size,
        include_v1_v2=False,
        memmap_dir=tmp_dir / "build",
    )
    tf = extract_single_pass_features(
        test_paths,
        encoder,
        device,
        preprocessing,
        batch_size=batch_size,
        include_v1_v2=False,
        memmap_dir=tmp_dir / "test",
    )
    return bf, tf


def _prepare_shared_coreset_tokens(
    build_tokens_per_scale: list[torch.Tensor],
    *,
    max_select: int,
    device: torch.device,
    seed: int,
) -> tuple[list[torch.Tensor], list[dict[str, int]]]:
    ordered_list: list[torch.Tensor] = []
    metas: list[dict[str, int]] = []
    for s_idx, tok in enumerate(build_tokens_per_scale):
        flat = tok.reshape(-1, tok.shape[-1])
        idx, meta = greedy_kcenter_coreset_indices(
            flat,
            max_select=max_select,
            device=device,
            proj_dim=128,
            seed=seed + 31 * s_idx,
        )
        sel = flat[torch.as_tensor(idx, dtype=torch.long)].float().cpu().contiguous()
        ordered_list.append(sel)
        metas.append(meta)
    return ordered_list, metas


def _run_dev27_equal_macro_bootstrap(
    map_files: dict[tuple[str, str], Path],
    contrasts: list[tuple[str, str, str]],
    *,
    n_resamples: int,
    seed: int = STAGE8_ROOT_SEED,
) -> list[dict[str, Any]]:
    """Compute exact 0.5*MVTec + 0.5*VisA replicate-aligned paired image-cluster bootstrap."""
    results: list[dict[str, Any]] = []
    for c_idx, (name, key_a, key_b) in enumerate(contrasts):
        mv_items: list[dict[str, Any]] = []
        vi_items: list[dict[str, Any]] = []
        for ds, cat in DEV_PAIRS:
            p = map_files.get((ds, cat))
            if p is None or not p.is_file():
                continue
            with np.load(p) as z:
                if key_a not in z.files or key_b not in z.files:
                    continue
                item = {
                    "category": f"{ds}__{cat}",
                    "masks": z["masks"].astype(bool),
                    "labels": z["labels"].astype(np.int64),
                    "valid_loc": z["valid_loc"].astype(bool),
                    "maps_a": z[key_a].astype(np.float32),
                    "maps_b": z[key_b].astype(np.float32),
                }
            if ds == "mvtec_ad":
                mv_items.append(item)
            else:
                vi_items.append(item)
        if not mv_items or not vi_items:
            continue
        b_mv = paired_image_bootstrap(mv_items, n_resamples=n_resamples, seed=seed + 100 * c_idx)
        b_vi = paired_image_bootstrap(vi_items, n_resamples=n_resamples, seed=seed + 100 * c_idx + 1)
        m_len = min(len(b_mv["macro_samples_pp"]), len(b_vi["macro_samples_pp"]))
        comb = 0.5 * b_mv["macro_samples_pp"][:m_len] + 0.5 * b_vi["macro_samples_pp"][:m_len]
        lo = float(np.percentile(comb, 2.5))
        hi = float(np.percentile(comb, 97.5))
        verdict = "WIN" if lo > 0.5 else ("LOSS" if hi < -0.5 else ("EQUIVALENT" if (lo >= -0.5 and hi <= 0.5) else "INCONCLUSIVE"))
        results.append({
            "contrast": name,
            "key_a": key_a,
            "key_b": key_b,
            "n_mvtec": len(mv_items),
            "n_visa": len(vi_items),
            "mvtec_mean_pp": float(b_mv["macro_delta_mean_pp"]),
            "visa_mean_pp": float(b_vi["macro_delta_mean_pp"]),
            "dev_equal_macro_mean_pp": float(np.mean(comb)),
            "ci95_low_pp": lo,
            "ci95_high_pp": hi,
            "verdict_050": verdict,
            "n_resamples": int(m_len),
        })
    return results


def _score_fp32_same_rank(
    spectra: list[PCASpectrum],
    test_tokens_per_scale: list[torch.Tensor],
    cols_per_scale: list[int],
    side: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unquantized FP32 subspace score matching exact column count & side."""
    fp32_heads = []
    for spec, m_c in zip(spectra, cols_per_scale, strict=True):
        m_eff = max(0, min(int(m_c), spec.dim))
        if side == "top":
            u_m = spec.evecs[:, :m_eff].to(device=device, dtype=torch.float32)
        else:
            u_m = spec.evecs[:, spec.dim - m_eff :].to(device=device, dtype=torch.float32)
        fp32_heads.append({
            "mu": spec.mu.to(device=device, dtype=torch.float32),
            "Q": u_m,
            "side": side,
            "dim": spec.dim,
            "m": m_eff,
            "codec": "fp32",
        })
    return score_multiscale_bank(test_tokens_per_scale, {"header": {"sw": [0.4, 0.6]}, "heads": fp32_heads}, device)


def _compute_dev27_class_level_stats(
    rows_pool: list[dict[str, Any]],
    contrasts: list[tuple[str, tuple[str, str], tuple[str, str]]],
    *,
    metrics: tuple[str, ...] = ("aupro_05_pct", "image_auroc_pct"),
    n_resamples: int = 10_000,
    seed: int = STAGE8_ROOT_SEED,
) -> list[dict[str, Any]]:
    """Compute stratified BCa + percentile CI + sign-flip permutation + W/T/L on Dev-27 class deltas."""
    index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in rows_pool:
        key = (str(r["dataset"]), str(r["category"]), str(r["arm"]), str(r["budget"]))
        if key not in index:
            index[key] = r

    out: list[dict[str, Any]] = []
    for c_i, (cname, (arm_a, bud_a), (arm_b, bud_b)) in enumerate(contrasts):
        for m_i, metric_key in enumerate(metrics):
            deltas_by_stratum: dict[str, dict[str, float]] = {"mvtec_ad": {}, "visa": {}}
            for ds, cat in DEV_PAIRS:
                ra = index.get((ds, cat, arm_a, bud_a))
                rb = index.get((ds, cat, arm_b, bud_b))
                if ra is None or rb is None:
                    continue
                va = float(ra.get(metric_key, float("nan")))
                vb = float(rb.get(metric_key, float("nan")))
                if math.isfinite(va) and math.isfinite(vb):
                    deltas_by_stratum[ds][cat] = va - vb
            if not deltas_by_stratum["mvtec_ad"] or not deltas_by_stratum["visa"]:
                continue
            stat = stratified_class_level_inference(
                deltas_by_stratum,
                stratum_weights={"mvtec_ad": 0.5, "visa": 0.5},
                n_resamples=n_resamples,
                tie_margin_pp=0.50,
                seed=seed + 100 * c_i + 17 * m_i,
            )
            out.append({
                "contrast": cname,
                "metric": metric_key,
                "arm_a": arm_a,
                "budget_a": bud_a,
                "arm_b": arm_b,
                "budget_b": bud_b,
                **stat,
            })
    return out


# ---------------------------------------------------------------------------
# SESSION 0: Pilot 2 Classes + Bitwise Gates + CPU Cache Audits
# ---------------------------------------------------------------------------


def run_session0(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    s0_dir = out_dir / "session0_pilot_audit"
    s0_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [SESSION 0] Pilot 2 Classes + Bitwise Gates + CPU Audits ===", flush=True)

    # 1) CPU Audit A: Blind Small-AUPRO@5% & Small-frac AUPRO@5% from existing blind_maps_cache
    blind_cache_dir = _find_subdir(
        drive_out,
        ("07_caches_and_checkpoints/blind_maps_cache", "blind_maps_cache"),
    )
    blind_small_rows: list[dict[str, Any]] = []
    if blind_cache_dir is not None:
        print(f"  [0A] Computing Blind Small-AUPRO from {blind_cache_dir}...", flush=True)
        for npz_p in sorted(blind_cache_dir.glob("*.npz")):
            with np.load(npz_p) as z:
                if "masks" not in z.files or "labels" not in z.files:
                    continue
                masks = z["masks"].astype(bool)
                labels = z["labels"].astype(np.int64)
                ev = ExtendedLocalization(masks).on_device(device)
                model_keys = [
                    k
                    for k in z.files
                    if k not in ("masks", "labels", "valid_loc", "mask_geometry")
                    and z[k].ndim == 3
                    and z[k].shape == masks.shape
                ]
                for mkey in sorted(model_keys):
                    maps_t = torch.as_tensor(z[mkey].astype(np.float32), device=device)
                    scores_t = maps_t.flatten(1).topk(max(1, int(round(maps_t[0].numel() * 0.01))), dim=1).values.mean(1)
                    met = evaluate_predictions(labels, masks, scores_t, maps_t, device, evaluator=ev)
                    blind_small_rows.append({
                        "cache_file": npz_p.name,
                        "model": mkey,
                        "aupro_05_pct": 100.0 * float(met["aupro_05"]),
                        "small_aupro_05_pct": 100.0 * float(met["small_aupro_05"]) if met["small_aupro_05"] is not None else float("nan"),
                        "small_frac_aupro_05_pct": 100.0 * float(met["small_frac_aupro_05"]) if met["small_frac_aupro_05"] is not None else float("nan"),
                        "pixel_ap_pct": 100.0 * float(met["pixel_ap"]),
                        "regions": int(met["regions"]),
                        "small_regions": int(met["small_regions"]),
                        "small_frac_regions": int(met["small_frac_regions"]),
                    })
        _write_csv(s0_dir / "blind_small_aupro_from_cache.csv", blind_small_rows)
        print(f"       Saved {len(blind_small_rows)} rows to blind_small_aupro_from_cache.csv", flush=True)
    else:
        print("  [0A] blind_maps_cache not found on Drive; skipping cached Blind Small-AUPRO.", flush=True)

    # 2) Pilot 2 classes on GPU: bitwise gate, ADC exactness, byte cap round-trip, entropy coding, dead-zone, id-bootstrap
    encoder = load_dinov2_encoder("b14", device, max_block=8)
    pilot_reports: list[dict[str, Any]] = []
    all_gates_passed = True

    for ds, cat in PILOT_PAIRS:
        print(f"  [0B] Pilot category {ds}/{cat}...", flush=True)
        m_path = manifests_dir / ds / f"{cat}.json"
        sp = load_locked_manifest_split(m_path, datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8_pilot") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)
        bf, tf = _extract_split_tokens(
            sp["splits"]["build"]["paths"],
            sp["splits"]["test"]["paths"],
            encoder,
            device,
            sp["preprocessing"],
            tmp_mm,
        )
        build_toks = [bf["sub_392"], bf["sub_784"]]
        test_toks = [tf["sub_392"], tf["sub_784"]]

        spectra = [fit_pca_spectrum(t, device=device) for t in build_toks]
        covs_f64 = [compute_build_cov_f64(t, device=device)[1] for t in build_toks]

        # Gate 1: Bitwise diag(H) == I == RTN_f64 and H_1 == Stage 7 S2 on both scales
        bitwise_gates = []
        dz_raw = []
        dz_dct = []
        for s_idx, (spec, cov) in enumerate(zip(spectra, covs_f64, strict=True)):
            u_m = spec.evecs[:, spec.dim - min(spec.k_minor, 80) :]
            bg = verify_diag_h_bitwise_gate(u_m, cov, gamma=S2_GAMMA)
            bitwise_gates.append({"scale": s_idx, **bg})
            all_gates_passed = all_gates_passed and bool(bg["passed"])
            dz_raw.append(compute_dead_zone_stats(u_m))
            dz_dct.append(compute_dead_zone_stats(dct2_matrix(spec.dim, dtype=torch.float32) @ u_m))

        # Gate 2: Table 8 Coreset INT8 / PQ / RP-PCA byte-cap & ADC exactness check
        ord_bank, pool_meta = _prepare_shared_coreset_tokens(
            build_toks, max_select=1600, device=device, seed=STAGE8_ROOT_SEED
        )
        ci_64 = encode_coreset_int8_bank(ord_bank, budget_bytes=64 * 1024, codec="int8", pool_meta=pool_meta)
        pq_64 = encode_coreset_pq_bank(ord_bank, budget_bytes=64 * 1024, m_sub=32, k_centroids=16, device=device, pool_meta=pool_meta)
        rp_64 = encode_rp_pca_bank(build_toks, budget_bytes=64 * 1024, device=device)
        byte_ok = (
            ci_64["raw_bytes"] <= 64 * 1024
            and pq_64["raw_bytes"] <= 64 * 1024
            and rp_64["raw_bytes"] <= 64 * 1024
        )
        all_gates_passed = all_gates_passed and byte_ok

        # ADC vs explicit decoded-centroid 1-NN exactness on 1 test image
        ld_pq = load_coreset_pq_bank(pq_64["payload"], device)
        sample_tok = test_toks[0][:1]  # (1, 784, 768)
        adc_map = score_coreset_pq_bank([sample_tok, test_toks[1][:1]], ld_pq, device, blur_sigma=0.0)[1]
        # Direct check on scale 0 raw distances
        recon_vecs = decode_pq_bank_vectors(ld_pq["heads"][0])
        q0 = sample_tok.reshape(-1, sample_tok.shape[-1]).to(device=device, dtype=torch.float32)
        ref_d = torch.cdist(q0, recon_vecs).amin(dim=1)
        from ..stage8_baselines import _score_single_scale_pq_adc

        adc_d = _score_single_scale_pq_adc(sample_tok, ld_pq["heads"][0], device).reshape(-1)
        adc_max_err = float((ref_d - adc_d).abs().max().item())
        adc_ok = adc_max_err < 1e-3
        all_gates_passed = all_gates_passed and adc_ok

        # Gate 3: Entropy coding audit (zlib + zstd) & Identity-index bootstrap diagnostic
        ev = ExtendedLocalization(sp["masks"]).on_device(device)
        enc_bplus_256 = encode_class_bank(spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024))
        enc_top_256 = encode_class_bank(spectra, SubspaceCodecConfig(side_mode="top", codec="int8", budget_bytes=256 * 1024))
        enc_c1_64 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=64 * 1024, solver="rtn")
        enc_s2_64 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=64 * 1024, solver="gptq")

        entropy_rows = {
            "Bplus_256k": entropy_coding_audit(enc_bplus_256["payload"]),
            "C1_64k": entropy_coding_audit(enc_c1_64["payload"]),
            "S2_64k": entropy_coding_audit(enc_s2_64["payload"]),
            "CoresetINT8_64k": entropy_coding_audit(ci_64["payload"]),
            "CoresetPQ_64k": entropy_coding_audit(pq_64["payload"]),
        }

        ld_b256 = load_class_bank(enc_bplus_256["payload"], device)
        ld_t256 = load_class_bank(enc_top_256["payload"], device)
        ld_c1 = load_class_bank(enc_c1_64["payload"], device)
        ld_s2 = load_class_bank(enc_s2_64["payload"], device)
        _, mp_b256 = score_multiscale_bank(test_toks, ld_b256, device)
        _, mp_t256 = score_multiscale_bank(test_toks, ld_t256, device)
        sc_c1, mp_c1 = score_multiscale_bank(test_toks, ld_c1, device)
        sc_s2, mp_s2 = score_multiscale_bank(test_toks, ld_s2, device)
        met_c1 = evaluate_predictions(sp["labels"], sp["masks"], sc_c1, mp_c1, device, evaluator=ev)
        met_s2 = evaluate_predictions(sp["labels"], sp["masks"], sc_s2, mp_s2, device, evaluator=ev)

        id_boot_s2_c1 = identity_index_bootstrap_diagnostic(
            sp["masks"],
            mp_s2.cpu().numpy(),
            mp_c1.cpu().numpy(),
            labels=sp["labels"],
            n_resamples=n_bootstrap,
            seed=STAGE8_ROOT_SEED,
        )
        id_boot_b_t = identity_index_bootstrap_diagnostic(
            sp["masks"],
            mp_b256.cpu().numpy(),
            mp_t256.cpu().numpy(),
            labels=sp["labels"],
            n_resamples=n_bootstrap,
            seed=STAGE8_ROOT_SEED + 1,
        )

        pilot_reports.append({
            "dataset": ds,
            "category": cat,
            "bitwise_gates": bitwise_gates,
            "byte_caps_ok": byte_ok,
            "coreset_int8_64k_bytes": ci_64["raw_bytes"],
            "coreset_pq_64k_bytes": pq_64["raw_bytes"],
            "rp_pca_64k_bytes": rp_64["raw_bytes"],
            "adc_max_abs_err": adc_max_err,
            "adc_ok": adc_ok,
            "c1_64k_aupro_05_pct": 100.0 * float(met_c1["aupro_05"]),
            "s2_64k_aupro_05_pct": 100.0 * float(met_s2["aupro_05"]),
            "dead_zone_raw_scale0": dz_raw[0],
            "dead_zone_dct_scale0": dz_dct[0],
            "entropy_coding": entropy_rows,
            "identity_bootstrap_s2_vs_c1_64k": id_boot_s2_c1,
            "identity_bootstrap_bplus_vs_top_256k": id_boot_b_t,
        })

        del bf, tf, build_toks, test_toks, ev
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()

    summary = {
        "protocol_version": STAGE8_PROTOCOL_VERSION,
        "runtime": get_runtime_fingerprint(),
        "passed": bool(all_gates_passed),
        "blind_small_rows_count": len(blind_small_rows),
        "pilots": pilot_reports,
    }
    _write_json(s0_dir / "session0_summary.json", summary)
    print(f"=== [SESSION 0 COMPLETE] passed={all_gates_passed} ===", flush=True)
    return summary


# ---------------------------------------------------------------------------
# SESSION 1 + 2: Dev-27 Single-Pass Table 8 + S2 Mechanism & Robustness
# ---------------------------------------------------------------------------


def run_session1_2(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
    run_s14: bool = True,
    run_ad2_128k_fp32: bool = True,
) -> dict[str, Any]:
    s1_dir = out_dir / "session1_table8_dev27"
    s2_dir = out_dir / "session2_s2_mechanism_dev27"
    maps_dir = s1_dir / "dev27_maps_cache"
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session1_2")
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== [SESSION 1 + 2] Dev-27 Single-Pass Table 8 + S2 Mechanisms ===", flush=True)
    encoder_b14 = load_dinov2_encoder("b14", device, max_block=8)

    table8_rows: list[dict[str, Any]] = []
    mech_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    tau_rows: list[dict[str, Any]] = []
    gamma_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    nbuild_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    entropy_rows: list[dict[str, Any]] = []
    map_files: dict[tuple[str, str], Path] = {}

    for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
        uid = f"s12__{ds}__{cat}"
        kspec = {"protocol": STAGE8_PROTOCOL_VERSION, "dataset": ds, "category": cat, "v": 2}
        npz_p = maps_dir / f"{ds}__{cat}.npz"
        map_files[(ds, cat)] = npz_p

        cached = ckpt.load(uid, kspec)
        if cached is not None and npz_p.is_file():
            print(f"  [{idx_cat+1:02d}/27] RESUME {ds}/{cat}", flush=True)
            table8_rows.extend(cached["table8"])
            mech_rows.extend(cached["mech"])
            leakage_rows.extend(cached["leakage"])
            tau_rows.extend(cached["tau"])
            gamma_rows.extend(cached["gamma"])
            order_rows.extend(cached["order"])
            nbuild_rows.extend(cached["nbuild"])
            control_rows.extend(cached["controls"])
            entropy_rows.extend(cached["entropy"])
            continue

        t_cat0 = perf_counter()
        print(f"  [{idx_cat+1:02d}/27] RUN {ds}/{cat}...", flush=True)
        m_path = manifests_dir / ds / f"{cat}.json"
        sp = load_locked_manifest_split(m_path, datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8_s12") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)

        bf, tf = _extract_split_tokens(
            sp["splits"]["build"]["paths"],
            sp["splits"]["test"]["paths"],
            encoder_b14,
            device,
            sp["preprocessing"],
            tmp_mm,
        )
        build_toks = [bf["sub_392"], bf["sub_784"]]
        test_toks = [tf["sub_392"], tf["sub_784"]]
        labels = sp["labels"]
        masks = sp["masks"]
        ev = ExtendedLocalization(masks).on_device(device)

        # Normal test tokens ONLY for post-QR out-of-build leakage diagnostic (NEVER used in fitting!)
        norm_idx = np.flatnonzero(labels == 0)
        test_norm_toks = [
            t[torch.as_tensor(norm_idx, dtype=torch.long)] if norm_idx.size > 0 else t[:0]
            for t in test_toks
        ]

        spectra = [fit_pca_spectrum(t, device=device) for t in build_toks]
        covs_f64 = [compute_build_cov_f64(t, device=device)[1] for t in build_toks]
        m_builds = [compute_second_moment_about_mu_f64(t, s.mu, device=device) for t, s in zip(build_toks, spectra, strict=True)]
        m_test_norms = [compute_second_moment_about_mu_f64(t, s.mu, device=device) for t, s in zip(test_norm_toks, spectra, strict=True)]

        c_t8: list[dict[str, Any]] = []
        c_mech: list[dict[str, Any]] = []
        c_leak: list[dict[str, Any]] = []
        c_tau: list[dict[str, Any]] = []
        c_gam: list[dict[str, Any]] = []
        c_ord: list[dict[str, Any]] = []
        c_nb: list[dict[str, Any]] = []
        c_ctrl: list[dict[str, Any]] = []
        c_ent: list[dict[str, Any]] = []

        saved_maps: dict[str, np.ndarray] = {
            "masks": masks.astype(np.uint8),
            "labels": labels.astype(np.int64),
            "valid_loc": sp["valid_loc"].astype(bool),
        }

        def _eval_and_record(
            target_list: list[dict[str, Any]],
            group: str,
            arm: str,
            b_lbl: str,
            raw_b: int,
            slack_b: int,
            feas: bool,
            sc: torch.Tensor,
            mp: torch.Tensor,
            *,
            save_key: str | None = None,
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            met = evaluate_predictions(labels, masks, sc, mp, device, evaluator=ev)
            row = _metric_row_base(ds, cat, group, arm, b_lbl, raw_b, slack_b, feas, met, extra=extra)
            target_list.append(row)
            if save_key is not None:
                saved_maps[save_key] = mp.detach().cpu().numpy().astype(np.float16)
            return row

        # --- Reference SC3B arms + Ultra-Low 16k/32k + A5 Fair Top-Side 4-bit ---
        enc_fp16 = encode_class_bank(spectra, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))
        ld_fp16 = load_class_bank(enc_fp16["payload"], device)
        sc_fp16, mp_fp16 = score_multiscale_bank(test_toks, ld_fp16, device)
        _eval_and_record(c_t8, "sc3b_ref", "top_fp16", "full", enc_fp16["raw_bytes"], 0, True, sc_fp16, mp_fp16, save_key="top_fp16_full")
        c_ent.append({"dataset": ds, "category": cat, "arm": "top_fp16_full", **entropy_coding_audit(enc_fp16["payload"])})

        enc_s2_full_payload: bytes | None = None
        for b_lbl, cap in ALL_CURVE_BUDGET_CAPS.items():
            # B+ (INT8)
            enc_bp = encode_class_bank(spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap))
            ld_bp = load_class_bank(enc_bp["payload"], device)
            sc_bp, mp_bp = score_multiscale_bank(test_toks, ld_bp, device)
            skey_bp = f"Bplus_{b_lbl}" if b_lbl in ("32k", "64k", "128k", "256k", "full") else None
            _eval_and_record(c_t8, "sc3b_ours", "Bplus_int8", b_lbl, enc_bp["raw_bytes"], (cap - enc_bp["raw_bytes"]) if cap else 0, enc_bp["feasible"], sc_bp, mp_bp, save_key=skey_bp)
            if b_lbl in ("64k", "256k", "full"):
                c_ent.append({"dataset": ds, "category": cat, "arm": f"Bplus_{b_lbl}", **entropy_coding_audit(enc_bp["payload"])})

            # C1 (Left-DCT + RTN INT4)
            enc_c1 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, transform="left_dct", solver="rtn")
            ld_c1 = load_class_bank(enc_c1["payload"], device)
            sc_c1, mp_c1 = score_multiscale_bank(test_toks, ld_c1, device)
            skey_c1 = f"C1_{b_lbl}" if b_lbl in ("32k", "64k", "full") else None
            _eval_and_record(c_t8, "sc3b_ours", "C1_left_dct_rtn", b_lbl, enc_c1["raw_bytes"], enc_c1["slack_bytes"], enc_c1["feasible"], sc_c1, mp_c1, save_key=skey_c1)

            # S2 (Left-DCT + GPTQ INT4)
            enc_s2 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, transform="left_dct", solver="gptq", hessian_mode="full", gamma=S2_GAMMA)
            if b_lbl == "full":
                enc_s2_full_payload = enc_s2["payload"]
            ld_s2 = load_class_bank(enc_s2["payload"], device)
            sc_s2, mp_s2 = score_multiscale_bank(test_toks, ld_s2, device)
            skey_s2 = f"S2_{b_lbl}" if b_lbl in ("32k", "64k", "128k", "256k", "full") else None
            _eval_and_record(c_t8, "sc3b_ours", "S2_gptq_int4", b_lbl, enc_s2["raw_bytes"], enc_s2["slack_bytes"], enc_s2["feasible"], sc_s2, mp_s2, save_key=skey_s2)
            if b_lbl in ("64k", "full"):
                c_ent.append({"dataset": ds, "category": cat, "arm": f"S2_{b_lbl}", **entropy_coding_audit(enc_s2["payload"])})

            if b_lbl in ("64k", "128k", "256k"):
                sc_msr, mp_msr = _score_fp32_same_rank(spectra, test_toks, enc_s2["cols_per_scale"], "minor", device)
                _eval_and_record(
                    c_t8, "sc3b_same_rank_fp32", "minor_fp32_same_rank", b_lbl, 0, 0, True, sc_msr, mp_msr,
                    extra={"cols_392": enc_s2["cols_per_scale"][0], "cols_784": enc_s2["cols_per_scale"][1]},
                )

            # A5: Fair Top-Side 4-bit Controls (RTN, S1 MSE-clip, S2 GPTQ, and exact FP32 same-rank)
            enc_tc1 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, side_mode="top", transform="left_dct", solver="rtn")
            ld_tc1 = load_class_bank(enc_tc1["payload"], device)
            sc_tc1, mp_tc1 = score_multiscale_bank(test_toks, ld_tc1, device)
            _eval_and_record(
                c_t8, "table8_top_int4", "top_left_dct_rtn", b_lbl, enc_tc1["raw_bytes"], enc_tc1["slack_bytes"], enc_tc1["feasible"], sc_tc1, mp_tc1,
                save_key=f"top_c1_{b_lbl}" if b_lbl in ("32k", "64k", "full") else None,
                extra={"cols_392": enc_tc1["cols_per_scale"][0], "cols_784": enc_tc1["cols_per_scale"][1]},
            )

            enc_ts1 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, side_mode="top", transform="left_dct", solver="rtn", use_s1_clip=True)
            ld_ts1 = load_class_bank(enc_ts1["payload"], device)
            sc_ts1, mp_ts1 = score_multiscale_bank(test_toks, ld_ts1, device)
            _eval_and_record(
                c_t8, "table8_top_int4", "top_left_dct_s1", b_lbl, enc_ts1["raw_bytes"], enc_ts1["slack_bytes"], enc_ts1["feasible"], sc_ts1, mp_ts1,
                save_key=f"top_s1_{b_lbl}" if b_lbl in ("32k", "64k", "full") else None,
                extra={"cols_392": enc_ts1["cols_per_scale"][0], "cols_784": enc_ts1["cols_per_scale"][1]},
            )

            enc_ts2 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, side_mode="top", transform="left_dct", solver="gptq", hessian_mode="full", gamma=S2_GAMMA)
            ld_ts2 = load_class_bank(enc_ts2["payload"], device)
            sc_ts2, mp_ts2 = score_multiscale_bank(test_toks, ld_ts2, device)
            _eval_and_record(
                c_t8, "table8_top_int4", "top_left_dct_s2", b_lbl, enc_ts2["raw_bytes"], enc_ts2["slack_bytes"], enc_ts2["feasible"], sc_ts2, mp_ts2,
                save_key=f"top_s2_{b_lbl}" if b_lbl in ("32k", "64k", "full") else None,
                extra={"cols_392": enc_ts2["cols_per_scale"][0], "cols_784": enc_ts2["cols_per_scale"][1]},
            )

            sc_tsr, mp_tsr = _score_fp32_same_rank(spectra, test_toks, enc_tc1["cols_per_scale"], "top", device)
            _eval_and_record(
                c_t8, "sc3b_same_rank_fp32", "top_fp32_same_rank", b_lbl, 0, 0, True, sc_tsr, mp_tsr,
                save_key=f"top_fp32_sr_{b_lbl}" if b_lbl == "64k" else None,
                extra={"cols_392": enc_tc1["cols_per_scale"][0], "cols_784": enc_tc1["cols_per_scale"][1]},
            )

        # --- A1..A4 Gaussian Floor / Ceiling & Post-QR LW Weighted Minor ---
        lw_fits = [fit_ledoit_wolf_cov_f64(t, device=device) for t in build_toks]
        lw_mus = [x[0] for x in lw_fits]
        lw_sigmas = [x[1] for x in lw_fits]
        lw_alphas = [float(x[2]) for x in lw_fits]

        # A1: Mean-only floor (~3 KiB)
        enc_m0 = encode_mean_only_bank(spectra)
        sc_m0, mp_m0 = score_mean_only_bank(test_toks, enc_m0["payload"], device)
        _eval_and_record(c_t8, "table8_gaussian", "mean_only", "floor_3k", enc_m0["raw_bytes"], 0, True, sc_m0, mp_m0, save_key="mean_only")

        # A2: Diagonal Ledoit-Wolf floor (~6 KiB)
        enc_dg = encode_diag_lw_bank(lw_mus, lw_sigmas)
        sc_dg, mp_dg = score_diag_lw_bank(test_toks, enc_dg["payload"], device)
        _eval_and_record(
            c_t8, "table8_gaussian", "diag_lw", "floor_6k", enc_dg["raw_bytes"], 0, True, sc_dg, mp_dg,
            save_key="diag_lw", extra={"lw_alpha_392": lw_alphas[0], "lw_alpha_784": lw_alphas[1]},
        )

        # A3: Full Cholesky-FP16 Ledoit-Wolf Mahalanobis high-byte reference (~1,156.5 KiB)
        enc_mh = encode_full_mahalanobis_lw_bank(lw_mus, lw_sigmas)
        sc_mh, mp_mh = score_full_mahalanobis_lw_bank(test_toks, enc_mh["payload"], device)
        _eval_and_record(
            c_t8, "table8_gaussian", "full_mahalanobis_lw", "full_1156k", enc_mh["raw_bytes"], 0, True, sc_mh, mp_mh,
            save_key="full_mahal_lw", extra={"lw_alpha_392": lw_alphas[0], "lw_alpha_784": lw_alphas[1]},
        )

        # A4: Post-QR Diagonal LW Weighted Minor (full & strictly <=64 KiB)
        if enc_s2_full_payload is not None:
            wm_f_meta, sc_wmf, mp_wmf = encode_and_score_weighted_minor_lw(
                enc_s2_full_payload, lw_sigmas, test_toks, device, budget_bytes=None
            )
            _eval_and_record(
                c_t8, "table8_weighted_minor", "S2_weighted_minor_lw", "full",
                wm_f_meta["raw_bytes"], 0, wm_f_meta["feasible"], sc_wmf, mp_wmf,
                save_key="S2_wminor_full", extra={"extra_weight_bytes": wm_f_meta["extra_weight_bytes"]},
            )
        cap_64 = 64 * 1024
        inner_cap = cap_64 - 360
        enc_s2_wm64 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=inner_cap, transform="left_dct", solver="gptq", gamma=S2_GAMMA)
        wm64_extra = 2 * sum(enc_s2_wm64["cols_per_scale"])
        while enc_s2_wm64["raw_bytes"] + wm64_extra > cap_64 and inner_cap > 4096:
            inner_cap -= max(384, (enc_s2_wm64["raw_bytes"] + wm64_extra) - cap_64)
            enc_s2_wm64 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=inner_cap, transform="left_dct", solver="gptq", gamma=S2_GAMMA)
            wm64_extra = 2 * sum(enc_s2_wm64["cols_per_scale"])
        wm_64_meta, sc_wm64, mp_wm64 = encode_and_score_weighted_minor_lw(
            enc_s2_wm64["payload"], lw_sigmas, test_toks, device, budget_bytes=cap_64
        )
        _eval_and_record(
            c_t8, "table8_weighted_minor", "S2_weighted_minor_lw", "64k",
            wm_64_meta["raw_bytes"], wm_64_meta["slack_bytes"], wm_64_meta["feasible"], sc_wm64, mp_wm64,
            save_key="S2_wminor_64k", extra={"extra_weight_bytes": wm_64_meta["extra_weight_bytes"]},
        )

        # --- SESSION 1: Table 8 External Baselines (same tokens, exact byte cap) ---
        # Shared greedy k-center coreset ordering for Coreset+INT8, Coreset+PQ, and Coreset FP16 full
        # Compute max needed vectors across 256k PQ (K=16 -> ~6652 vecs/scale) and full (10% capped at 16384)
        max_coreset = min(CORESET_FULL_MAX_PER_SCALE, max(7000, max(int(t.shape[0] * t.shape[1] * 0.10) for t in build_toks)))
        ord_bank, pool_meta = _prepare_shared_coreset_tokens(
            build_toks, max_select=max_coreset, device=device, seed=STAGE8_ROOT_SEED + idx_cat
        )

        # 1A. Coreset FP16 Full (10% coreset capped at 16384/scale)
        full_counts = [min(int(t.shape[0]), max(1, int(round(pm["n_total"] * 0.10)))) for t, pm in zip(ord_bank, pool_meta, strict=True)]
        full_bank_slice = [t[:n_k] for t, n_k in zip(ord_bank, full_counts, strict=True)]
        enc_cf = encode_coreset_int8_bank(full_bank_slice, budget_bytes=None, codec="fp16", pool_meta=pool_meta)
        ld_cf = load_coreset_bank(enc_cf["payload"], device)
        sc_cf, mp_cf = score_coreset_bank(test_toks, ld_cf, device)
        _eval_and_record(
            c_t8, "table8_coreset", "coreset_fp16", "full", enc_cf["raw_bytes"], 0, True, sc_cf, mp_cf,
            save_key="coreset_fp16_full", extra={"counts_392": full_counts[0], "counts_784": full_counts[1]},
        )

        # 1B. Coreset + INT8 & Coreset + PQ (K in {16, 32, 64}) & RP-PCA & Two-Scale FP16 & Single-Scale Subspace
        for b_lbl in ("64k", "128k", "256k"):
            cap = int(BUDGET_CAPS[b_lbl])

            # Coreset + INT8
            enc_ci = encode_coreset_int8_bank(ord_bank, budget_bytes=cap, codec="int8", pool_meta=pool_meta)
            ld_ci = load_coreset_bank(enc_ci["payload"], device)
            sc_ci, mp_ci = score_coreset_bank(test_toks, ld_ci, device)
            _eval_and_record(
                c_t8, "table8_coreset", "coreset_int8", b_lbl, enc_ci["raw_bytes"], enc_ci["slack_bytes"], enc_ci["feasible"], sc_ci, mp_ci,
                save_key=f"coreset_int8_{b_lbl}", extra={"counts_392": enc_ci["counts_per_scale"][0], "counts_784": enc_ci["counts_per_scale"][1]},
            )
            if b_lbl == "64k":
                c_ent.append({"dataset": ds, "category": cat, "arm": "coreset_int8_64k", **entropy_coding_audit(enc_ci["payload"])})

            # Coreset + PQ (sweep K in {16, 32, 64} on Dev to select best K per budget fairly)
            for k_c in PQ_K_GRID:
                enc_pq = encode_coreset_pq_bank(
                    ord_bank, budget_bytes=cap, m_sub=32, k_centroids=k_c, device=device, seed=STAGE8_ROOT_SEED + idx_cat, pool_meta=pool_meta
                )
                if not enc_pq["feasible"]:
                    continue
                ld_pq = load_coreset_pq_bank(enc_pq["payload"], device)
                sc_pq, mp_pq = score_coreset_pq_bank(test_toks, ld_pq, device)
                _eval_and_record(
                    c_t8, "table8_coreset_pq", f"coreset_pq_K{k_c}", b_lbl, enc_pq["raw_bytes"], enc_pq["slack_bytes"], enc_pq["feasible"], sc_pq, mp_pq,
                    save_key=f"coreset_pq_K{k_c}_{b_lbl}", extra={"counts_392": enc_pq["counts_per_scale"][0], "counts_784": enc_pq["counts_per_scale"][1], "pq_k": k_c},
                )
                if b_lbl == "64k" and k_c == 16:
                    c_ent.append({"dataset": ds, "category": cat, "arm": "coreset_pq_K16_64k", **entropy_coding_audit(enc_pq["payload"])})

            # Random Projection PCA (Ding & Kolaczyk 2013)
            enc_rp = encode_rp_pca_bank(build_toks, budget_bytes=cap, device=device, seed=STAGE8_ROOT_SEED + idx_cat)
            ld_rp = load_rp_pca_bank(enc_rp["payload"], device)
            sc_rp, mp_rp = score_rp_pca_bank(test_toks, ld_rp, device)
            _eval_and_record(
                c_t8, "table8_rp_pca", "rp_pca_fp16", b_lbl, enc_rp["raw_bytes"], enc_rp["slack_bytes"], enc_rp["feasible"], sc_rp, mp_rp,
                save_key=f"rp_pca_{b_lbl}", extra={"d_rp_392": enc_rp["d_rp_per_scale"][0], "d_rp_784": enc_rp["d_rp_per_scale"][1]},
            )

            # Two-scale FP16 Subspace (top & minor truncated)
            for s_mode in ("top", "adaptive"):
                enc_t2f, sc_t2f, mp_t2f = encode_and_score_twoscale_fp16_subspace(spectra, test_toks, side_mode=s_mode, budget_bytes=cap, device=device)
                _eval_and_record(
                    c_t8, "table8_fp16_subspace", f"twoscale_fp16_{s_mode}", b_lbl, enc_t2f["raw_bytes"], cap - enc_t2f["raw_bytes"], enc_t2f["feasible"], sc_t2f, mp_t2f,
                    save_key=f"twoscale_fp16_{s_mode}_{b_lbl}",
                )

            # Single-Scale Subspace (392-only & 784-only) for top_int8, B+, S2
            for s_idx, s_name in ((0, "392"), (1, "784")):
                for s_mode, codec_n, arm_lbl in (("top", "int8", f"single_{s_name}_top_int8"), ("adaptive", "int8", f"single_{s_name}_Bplus")):
                    enc_ss, sc_ss, mp_ss = encode_and_score_single_scale_subspace(
                        spectra[s_idx], test_toks[s_idx], side_mode=s_mode, codec=codec_n, budget_bytes=cap, device=device
                    )
                    _eval_and_record(
                        c_t8, "table8_single_scale", arm_lbl, b_lbl, enc_ss["raw_bytes"], cap - enc_ss["raw_bytes"], enc_ss["feasible"], sc_ss, mp_ss,
                        save_key=f"{arm_lbl}_{b_lbl}",
                    )
                enc_ss_s2 = encode_stage8_subspace_bank(
                    [spectra[s_idx]], [covs_f64[s_idx]], budget_bytes=cap, scale_weights=(1.0,), transform="left_dct", solver="gptq"
                )
                ld_ss_s2 = load_class_bank(enc_ss_s2["payload"], device)
                sc_ss_s2, mp_ss_s2 = score_multiscale_bank([test_toks[s_idx]], ld_ss_s2, device)
                _eval_and_record(
                    c_t8, "table8_single_scale", f"single_{s_name}_S2", b_lbl, enc_ss_s2["raw_bytes"], enc_ss_s2["slack_bytes"], enc_ss_s2["feasible"], sc_ss_s2, mp_ss_s2,
                    save_key=f"single_{s_name}_S2_{b_lbl}",
                )

        # Single-scale full-rank references
        for s_idx, s_name in ((0, "392"), (1, "784")):
            enc_ss_f, sc_ss_f, mp_ss_f = encode_and_score_single_scale_subspace(
                spectra[s_idx], test_toks[s_idx], side_mode="top", codec="fp16", budget_bytes=None, device=device
            )
            _eval_and_record(c_t8, "table8_single_scale", f"single_{s_name}_top_fp16", "full", enc_ss_f["raw_bytes"], 0, True, sc_ss_f, mp_ss_f)

        # --- SESSION 2: S2 Mechanism Factorial, Post-QR Test-Normal Leakage, Sweeps ---
        # 2A. H_lambda interpolation (0.0, 0.5, 1.0), S1-diagH, S1+S2, transform x solver at 64k & full
        mech_specs: list[tuple[str, dict[str, Any]]] = [
            ("H_lambda_0.0_C1", dict(transform="left_dct", solver="gptq", hessian_mode="interp", offdiag_lambda=0.0)),
            ("H_lambda_0.5", dict(transform="left_dct", solver="gptq", hessian_mode="interp", offdiag_lambda=0.5)),
            ("H_lambda_1.0_S2", dict(transform="left_dct", solver="gptq", hessian_mode="interp", offdiag_lambda=1.0)),
            ("S1_mse_clip", dict(transform="left_dct", solver="rtn", use_s1_clip=True, s1_diag_weighted=False)),
            ("S1_diagH_clip", dict(transform="left_dct", solver="rtn", use_s1_clip=True, s1_diag_weighted=True)),
            ("S1_plus_S2", dict(transform="left_dct", solver="gptq", use_s1_clip=True, s1_diag_weighted=False)),
            ("raw_rtn", dict(transform="raw", solver="rtn")),
            ("raw_gptq", dict(transform="raw", solver="gptq")),
            ("dct2d_rtn_C0", dict(transform="dct_2d", solver="rtn")),
            ("dct2d_gptq", dict(transform="dct_2d", solver="gptq")),
        ]
        for b_lbl in ("64k", "full"):
            cap = BUDGET_CAPS[b_lbl]
            for arm_name, kw in mech_specs:
                enc_m = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, **kw)
                ld_m = load_class_bank(enc_m["payload"], device, true_bases=enc_m["true_bases"])
                sc_m, mp_m = score_multiscale_bank(test_toks, ld_m, device)
                skey = f"mech_{arm_name}_{b_lbl}" if arm_name in ("H_lambda_0.0_C1", "H_lambda_0.5", "H_lambda_1.0_S2", "S1_diagH_clip", "S1_plus_S2", "raw_gptq", "dct2d_gptq") else None
                row_m = _eval_and_record(
                    c_mech, "s2_mechanism", arm_name, b_lbl, enc_m["raw_bytes"], enc_m["slack_bytes"], enc_m["feasible"], sc_m, mp_m,
                    save_key=skey,
                    extra={
                        "overflow_rate_mean": float(np.mean([d["overflow_rate"] for d in enc_m["q_diags"]])),
                        "sin_theta_max": float(max(d["sin_theta_max"] or 0.0 for d in ld_m["diagnostics"])),
                    },
                )
                # 2B. Post-QR Build & Held-Out Test-Normal Leakage + Theorem M3.1 upper bound for key arms
                if arm_name in ("H_lambda_0.0_C1", "H_lambda_0.5", "H_lambda_1.0_S2", "S1_diagH_clip", "dct2d_rtn_C0", "raw_rtn"):
                    from ..subspace_codec import deserialize_class_bank

                    hdr_m, s_arrs_m, _ = deserialize_class_bank(enc_m["payload"])
                    for s_idx, (sm_m, arr_m, spec_m, head_m) in enumerate(
                        zip(hdr_m["scales"], s_arrs_m, spectra, ld_m["heads"], strict=True)
                    ):
                        m_cols = int(sm_m["m"])
                        ret_idx = np.arange(spec_m.dim - m_cols, spec_m.dim, dtype=np.int64) if m_cols > 0 else np.zeros((0,), dtype=np.int64)
                        u_pre = _reconstruct_pre_qr_basis_from_sc3b(sm_m, arr_m).to(device=device)
                        lk = compute_post_qr_leakage_and_bound(
                            spec_m, ret_idx, u_pre, head_m["Q"], m_builds[s_idx], m_test_norms[s_idx], device
                        )
                        dz = compute_dead_zone_stats(enc_m["true_bases"][s_idx] if arm_name == "raw_rtn" else (dct2_matrix(spec_m.dim, dtype=torch.float32) @ enc_m["true_bases"][s_idx]))
                        c_leak.append({
                            "dataset": ds,
                            "category": cat,
                            "arm": arm_name,
                            "budget": b_lbl,
                            "scale": "392" if s_idx == 0 else "784",
                            "aupro_05_pct": row_m["aupro_05_pct"],
                            **lk,
                            "rho_dead_exact_max": dz["rho_dead_exact_max"],
                            "rho_dead_exact_mean": dz["rho_dead_exact_mean"],
                        })

        # 2C. Tau-sweep (fast from cached PCASpectrum!)
        for tau in TAU_GRID:
            tau_sps = [make_spectrum_for_tau(s, tau) for s in spectra]
            n_minor_chosen = sum(1 for s in tau_sps if s.adaptive_side == "minor")
            for arm_n, cfg_fn in (
                ("top_fp16_full", lambda: encode_class_bank(tau_sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))),
                ("top_int8_full", lambda: encode_class_bank(tau_sps, SubspaceCodecConfig(side_mode="top", codec="int8", budget_bytes=None))),
                ("Bplus_full", lambda: encode_class_bank(tau_sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
                ("S2_full", lambda: encode_stage8_subspace_bank(tau_sps, covs_f64, budget_bytes=None, side_mode="adaptive", solver="gptq")),
                ("S2_64k", lambda: encode_stage8_subspace_bank(tau_sps, covs_f64, budget_bytes=64 * 1024, side_mode="adaptive", solver="gptq")),
            ):
                enc_t = cfg_fn()
                ld_t = load_class_bank(enc_t["payload"], device)
                sc_t, mp_t = score_multiscale_bank(test_toks, ld_t, device)
                _eval_and_record(
                    c_tau, "tau_sweep", arm_n, "64k" if arm_n.endswith("64k") else "full",
                    enc_t["raw_bytes"], 0, enc_t["feasible"], sc_t, mp_t,
                    extra={
                        "tau": tau,
                        "k_top_392": tau_sps[0].k_top,
                        "k_top_784": tau_sps[1].k_top,
                        "k_minor_392": tau_sps[0].k_minor,
                        "k_minor_784": tau_sps[1].k_minor,
                        "minor_chosen_frac": float(n_minor_chosen) / 2.0,
                    },
                )

        # 2D. Gamma-sweep & actorder ablation for S2 at 64k and full
        for b_lbl in ("64k", "full"):
            cap = BUDGET_CAPS[b_lbl]
            for gam in GAMMA_GRID:
                enc_g = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, gamma=gam, order_mode="desc")
                ld_g = load_class_bank(enc_g["payload"], device)
                sc_g, mp_g = score_multiscale_bank(test_toks, ld_g, device)
                from ..subspace_codec import deserialize_class_bank

                hdr_g, s_arrs_g, _ = deserialize_class_bank(enc_g["payload"])
                min_smin = min(
                    float(torch.linalg.svdvals(_reconstruct_pre_qr_basis_from_sc3b(sm, ar)).min().item())
                    for sm, ar in zip(hdr_g["scales"], s_arrs_g, strict=True)
                    if int(sm["m"]) > 0
                )
                _eval_and_record(
                    c_gam, "gamma_sweep", f"S2_gamma_{gam:g}", b_lbl, enc_g["raw_bytes"], enc_g["slack_bytes"], enc_g["feasible"], sc_g, mp_g,
                    extra={
                        "gamma": gam,
                        "min_sigma_min_pre_qr": min_smin,
                        "overflow_rate_mean": float(np.mean([d["overflow_rate"] for d in enc_g["q_diags"]])),
                    },
                )

            for omode in ("desc", "natural", "asc"):
                enc_o = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=cap, gamma=S2_GAMMA, order_mode=omode)
                ld_o = load_class_bank(enc_o["payload"], device)
                sc_o, mp_o = score_multiscale_bank(test_toks, ld_o, device)
                _eval_and_record(
                    c_ord, "actorder_ablation", f"S2_order_{omode}", b_lbl, enc_o["raw_bytes"], enc_o["slack_bytes"], enc_o["feasible"], sc_o, mp_o,
                    extra={"order_mode": omode},
                )

        # 2E. N_build nested seeds (16, 64, 128) x 3 seeds + uncapped ALL normal train (build + calibration)
        n_avail_build = int(build_toks[0].shape[0])
        for nb_seed in (0, 1, 2):
            rng_nb = np.random.default_rng(STAGE8_ROOT_SEED + 1000 * nb_seed + idx_cat)
            perm_nb = rng_nb.permutation(n_avail_build)
            for n_sub in (16, 64, 128):
                eff_n = min(n_sub, n_avail_build)
                idx_t = torch.as_tensor(np.sort(perm_nb[:eff_n]), dtype=torch.long)
                sub_b = [t[idx_t] for t in build_toks]
                sub_sps = [fit_pca_spectrum(t, device=device) for t in sub_b]
                sub_covs = [compute_build_cov_f64(t, device=device)[1] for t in sub_b]
                for nb_arm, enc_fn in (
                    ("Bplus_full", lambda: encode_class_bank(sub_sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
                    ("C1_64k", lambda: encode_stage8_subspace_bank(sub_sps, sub_covs, budget_bytes=64 * 1024, solver="rtn")),
                    ("S2_64k", lambda: encode_stage8_subspace_bank(sub_sps, sub_covs, budget_bytes=64 * 1024, solver="gptq")),
                    ("S2_full", lambda: encode_stage8_subspace_bank(sub_sps, sub_covs, budget_bytes=None, solver="gptq")),
                ):
                    e_nb = enc_fn()
                    ld_nb = load_class_bank(e_nb["payload"], device)
                    sc_nb, mp_nb = score_multiscale_bank(test_toks, ld_nb, device)
                    _eval_and_record(
                        c_nb, "nbuild_s2", nb_arm, "64k" if nb_arm.endswith("64k") else "full",
                        e_nb["raw_bytes"], 0, e_nb["feasible"], sc_nb, mp_nb,
                        extra={"n_build_target": str(n_sub), "n_build_actual": eff_n, "nb_seed": nb_seed},
                    )

        cal_paths = sp["splits"]["calibration"]["paths"]
        if cal_paths:
            cf_tok = extract_single_pass_features(
                cal_paths, encoder_b14, device, sp["preprocessing"], batch_size=8, include_v1_v2=False, memmap_dir=tmp_mm / "cal"
            )
            all_b = [torch.cat([build_toks[0], cf_tok["sub_392"]], dim=0), torch.cat([build_toks[1], cf_tok["sub_784"]], dim=0)]
            all_sps = [fit_pca_spectrum(t, device=device) for t in all_b]
            all_covs = [compute_build_cov_f64(t, device=device)[1] for t in all_b]
            n_all_actual = int(all_b[0].shape[0])
            for nb_arm, enc_fn in (
                ("Bplus_full", lambda: encode_class_bank(all_sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
                ("C1_64k", lambda: encode_stage8_subspace_bank(all_sps, all_covs, budget_bytes=64 * 1024, solver="rtn")),
                ("S2_64k", lambda: encode_stage8_subspace_bank(all_sps, all_covs, budget_bytes=64 * 1024, solver="gptq")),
                ("S2_full", lambda: encode_stage8_subspace_bank(all_sps, all_covs, budget_bytes=None, solver="gptq")),
            ):
                e_nb = enc_fn()
                ld_nb = load_class_bank(e_nb["payload"], device)
                sc_nb, mp_nb = score_multiscale_bank(test_toks, ld_nb, device)
                _eval_and_record(
                    c_nb, "nbuild_s2", nb_arm, "64k" if nb_arm.endswith("64k") else "full",
                    e_nb["raw_bytes"], 0, e_nb["feasible"], sc_nb, mp_nb,
                    extra={"n_build_target": "all", "n_build_actual": n_all_actual, "nb_seed": -1},
                )
            del cf_tok, all_b

        # 2F. Blur, Fusion & mTop-k% image pooling micro-controls on S2 @64k
        enc_s2_64 = encode_stage8_subspace_bank(spectra, covs_f64, budget_bytes=64 * 1024, solver="gptq")
        ld_s2_64 = load_class_bank(enc_s2_64["payload"], device)
        for bmode in ("none", "box3", "gaussian_k3_s4", "gaussian_k25_s4"):
            for sw_lbl, sw in (("04_06", (0.4, 0.6)), ("05_05", (0.5, 0.5))):
                if bmode != "gaussian_k3_s4" and sw_lbl == "05_05":
                    continue  # Clean one-factor-at-a-time around baseline
                sc_c, mp_c = score_multiscale_with_controls(test_toks, ld_s2_64, device, blur_mode=bmode, scale_weights=sw, mtop1p_frac=0.01)
                _eval_and_record(
                    c_ctrl, "micro_controls", f"S2_64k_{bmode}_{sw_lbl}", "64k", enc_s2_64["raw_bytes"], enc_s2_64["slack_bytes"], True, sc_c, mp_c,
                    extra={"blur_mode": bmode, "scale_weights": sw_lbl, "mtop1p_frac": 0.01},
                )
        for mf in (0.005, 0.02):
            sc_mf, mp_mf = score_multiscale_with_controls(test_toks, ld_s2_64, device, blur_mode="gaussian_k3_s4", scale_weights=(0.4, 0.6), mtop1p_frac=mf)
            _eval_and_record(
                c_ctrl, "micro_controls", f"S2_64k_mtop_{mf:g}", "64k", enc_s2_64["raw_bytes"], enc_s2_64["slack_bytes"], True, sc_mf, mp_mf,
                extra={"blur_mode": "gaussian_k3_s4", "scale_weights": "04_06", "mtop1p_frac": mf},
            )

        # Save atomic map cache + category checkpoint
        np.savez_compressed(npz_p, **saved_maps)
        ckpt.save(
            uid,
            kspec,
            {
                "table8": c_t8,
                "mech": c_mech,
                "leakage": c_leak,
                "tau": c_tau,
                "gamma": c_gam,
                "order": c_ord,
                "nbuild": c_nb,
                "controls": c_ctrl,
                "entropy": c_ent,
            },
        )
        table8_rows.extend(c_t8)
        mech_rows.extend(c_mech)
        leakage_rows.extend(c_leak)
        tau_rows.extend(c_tau)
        gamma_rows.extend(c_gam)
        order_rows.extend(c_ord)
        nbuild_rows.extend(c_nb)
        control_rows.extend(c_ctrl)
        entropy_rows.extend(c_ent)

        del bf, tf, build_toks, test_toks, test_norm_toks, ev, saved_maps, ord_bank
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()
        print(f"         done in {perf_counter() - t_cat0:.1f}s", flush=True)

    # Write Dev-27 CSVs
    _write_csv(s1_dir / "stage8_table8_dev27.csv", table8_rows)
    _write_csv(s2_dir / "stage8_s2_mechanism_dev27.csv", mech_rows)
    _write_csv(s2_dir / "stage8_postqr_leakage_dev27.csv", leakage_rows)
    _write_csv(s2_dir / "stage8_tau_sweep_dev27.csv", tau_rows)
    _write_csv(s2_dir / "stage8_gamma_sweep_dev27.csv", gamma_rows)
    _write_csv(s2_dir / "stage8_actorder_dev27.csv", order_rows)
    _write_csv(s2_dir / "stage8_nbuild_s2_dev27.csv", nbuild_rows)
    _write_csv(s2_dir / "stage8_micro_controls_dev27.csv", control_rows)
    _write_csv(s2_dir / "stage8_entropy_coding_dev27.csv", entropy_rows)

    # Auto-select Dev-optimal PQ K per budget and Single-Scale (392 vs 784) strictly from Dev-27 equal-macro
    def _eq_macro(rows_list: list[dict[str, Any]], arm_name: str, b_lbl: str) -> float:
        mv = [r["aupro_05_pct"] for r in rows_list if r["arm"] == arm_name and r["budget"] == b_lbl and r["dataset"] == "mvtec_ad"]
        vi = [r["aupro_05_pct"] for r in rows_list if r["arm"] == arm_name and r["budget"] == b_lbl and r["dataset"] == "visa"]
        if not mv or not vi:
            return float("-inf")
        return 0.5 * float(np.mean(mv)) + 0.5 * float(np.mean(vi))

    locked_pq_k: dict[str, int] = {}
    for b_lbl in ("64k", "128k", "256k"):
        best_k = max(PQ_K_GRID, key=lambda k: _eq_macro(table8_rows, f"coreset_pq_K{k}", b_lbl))
        locked_pq_k[b_lbl] = int(best_k)

    best_single_scale = (
        "784"
        if _eq_macro(table8_rows, "single_784_S2", "64k") >= _eq_macro(table8_rows, "single_392_S2", "64k")
        else "392"
    )

    # Paired Dev-27 Bootstrap for key Table 8, A1..A5 & S2 Mechanism contrasts
    boot_contrasts: list[tuple[str, str, str]] = [
        ("T8_64k_S2_vs_CoresetINT8", "S2_64k", "coreset_int8_64k"),
        ("T8_64k_S2_vs_CoresetPQ", "S2_64k", f"coreset_pq_K{locked_pq_k['64k']}_64k"),
        ("T8_64k_S2_vs_RPPCA", "S2_64k", "rp_pca_64k"),
        ("T8_64k_S2_vs_SingleScaleS2", "S2_64k", f"single_{best_single_scale}_S2_64k"),
        ("T8_64k_MinorS2_vs_TopC1", "S2_64k", "top_c1_64k"),
        ("T8_64k_MinorS2_vs_TopS1", "S2_64k", "top_s1_64k"),
        ("T8_64k_MinorS2_vs_TopS2", "S2_64k", "top_s2_64k"),
        ("T8_64k_MinorS2_vs_TopFP32SameRank", "S2_64k", "top_fp32_sr_64k"),
        ("T8_64k_MinorS2_vs_WMinorLW", "S2_64k", "S2_wminor_64k"),
        ("T8_64k_MinorS2_vs_MeanOnly", "S2_64k", "mean_only"),
        ("T8_64k_MinorS2_vs_DiagLW", "S2_64k", "diag_lw"),
        ("T8_64k_MinorS2_vs_FullMahalLW", "S2_64k", "full_mahal_lw"),
        ("T8_full_S2_vs_FullMahalLW", "S2_full", "full_mahal_lw"),
        ("T8_256k_Bplus_vs_CoresetINT8", "Bplus_256k", "coreset_int8_256k"),
        ("T8_256k_Bplus_vs_CoresetPQ", "Bplus_256k", f"coreset_pq_K{locked_pq_k['256k']}_256k"),
        ("T8_256k_Bplus_vs_RPPCA", "Bplus_256k", "rp_pca_256k"),
        ("MECH_64k_H1_vs_H0", "mech_H_lambda_1.0_S2_64k", "mech_H_lambda_0.0_C1_64k"),
        ("MECH_64k_H05_vs_H0", "mech_H_lambda_0.5_64k", "mech_H_lambda_0.0_C1_64k"),
        ("MECH_64k_S2_vs_S1diagH", "mech_H_lambda_1.0_S2_64k", "mech_S1_diagH_clip_64k"),
        ("MECH_64k_S1plusS2_vs_S2", "mech_S1_plus_S2_64k", "mech_H_lambda_1.0_S2_64k"),
        ("MECH_64k_dct2dGPTQ_vs_S2", "mech_dct2d_gptq_64k", "mech_H_lambda_1.0_S2_64k"),
    ]
    boot_results = _run_dev27_equal_macro_bootstrap(map_files, boot_contrasts, n_resamples=n_bootstrap)
    _write_json(s1_dir / "stage8_dev27_bootstrap.json", boot_results)

    # Stratified Class-Level Inference (BCa + Percentile CI + Sign-Flip + W/T/L + LOCO)
    class_contrasts: list[tuple[str, tuple[str, str], tuple[str, str]]] = [
        ("CLS_64k_S2_vs_C1", ("S2_gptq_int4", "64k"), ("C1_left_dct_rtn", "64k")),
        ("CLS_64k_S2_vs_Bplus", ("S2_gptq_int4", "64k"), ("Bplus_int8", "64k")),
        ("CLS_64k_S2_vs_TopC1", ("S2_gptq_int4", "64k"), ("top_left_dct_rtn", "64k")),
        ("CLS_64k_S2_vs_TopS1", ("S2_gptq_int4", "64k"), ("top_left_dct_s1", "64k")),
        ("CLS_64k_S2_vs_TopS2", ("S2_gptq_int4", "64k"), ("top_left_dct_s2", "64k")),
        ("CLS_64k_S2_vs_TopFP32SR", ("S2_gptq_int4", "64k"), ("top_fp32_same_rank", "64k")),
        ("CLS_64k_S2_vs_WMinorLW", ("S2_gptq_int4", "64k"), ("S2_weighted_minor_lw", "64k")),
        ("CLS_64k_S2_vs_MeanOnly", ("S2_gptq_int4", "64k"), ("mean_only", "floor_3k")),
        ("CLS_64k_S2_vs_DiagLW", ("S2_gptq_int4", "64k"), ("diag_lw", "floor_6k")),
        ("CLS_64k_S2_vs_FullMahalLW", ("S2_gptq_int4", "64k"), ("full_mahalanobis_lw", "full_1156k")),
        ("CLS_64k_S2_vs_CoresetINT8", ("S2_gptq_int4", "64k"), ("coreset_int8", "64k")),
        ("CLS_64k_S2_vs_CoresetPQ", ("S2_gptq_int4", "64k"), (f"coreset_pq_K{locked_pq_k['64k']}", "64k")),
        ("CLS_64k_S2_vs_RPPCA", ("S2_gptq_int4", "64k"), ("rp_pca_fp16", "64k")),
        ("CLS_64k_S2_vs_SingleScaleS2", ("S2_gptq_int4", "64k"), (f"single_{best_single_scale}_S2", "64k")),
        ("CLS_256k_Bplus_vs_CoresetINT8", ("Bplus_int8", "256k"), ("coreset_int8", "256k")),
        ("CLS_256k_Bplus_vs_CoresetPQ", ("Bplus_int8", "256k"), (f"coreset_pq_K{locked_pq_k['256k']}", "256k")),
        ("CLS_full_S2_vs_topFP16", ("S2_gptq_int4", "full"), ("top_fp16", "full")),
        ("CLS_full_S2_vs_FullMahalLW", ("S2_gptq_int4", "full"), ("full_mahalanobis_lw", "full_1156k")),
        ("CLS_full_Bplus_vs_topFP16", ("Bplus_int8", "full"), ("top_fp16", "full")),
    ]
    class_stats = _compute_dev27_class_level_stats(
        table8_rows + mech_rows, class_contrasts, n_resamples=n_bootstrap
    )
    _write_json(s1_dir / "stage8_dev27_class_stats.json", class_stats)

    # Optional sub-pass A: S2 on DINOv2-S/14 (Dev-27)
    s14_rows: list[dict[str, Any]] = []
    if run_s14:
        print("\n  [2G] Running S2 vs C1 vs B+ on DINOv2-S/14 (Dev-27)...", flush=True)
        del encoder_b14
        torch.cuda.empty_cache()
        enc_s14 = load_dinov2_encoder("s14", device, max_block=8)
        ckpt_s14 = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session2_s14")
        for ds, cat in DEV_PAIRS:
            uid = f"s14__{ds}__{cat}"
            kspec = {"protocol": STAGE8_PROTOCOL_VERSION, "arch": "s14", "dataset": ds, "category": cat}
            cached_s14 = ckpt_s14.load(uid, kspec)
            if cached_s14 is not None:
                s14_rows.extend(cached_s14)
                continue
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
            tmp_mm = Path("/content/tmp_stage8_s14") / f"{ds}__{cat}"
            shutil.rmtree(tmp_mm, ignore_errors=True)
            bf, tf = _extract_split_tokens(
                sp["splits"]["build"]["paths"], sp["splits"]["test"]["paths"], enc_s14, device, sp["preprocessing"], tmp_mm
            )
            b_t = [bf["sub_392"], bf["sub_784"]]
            t_t = [tf["sub_392"], tf["sub_784"]]
            sps = [fit_pca_spectrum(t, device=device) for t in b_t]
            covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
            ev = ExtendedLocalization(sp["masks"]).on_device(device)
            cat_r: list[dict[str, Any]] = []
            for arm_n, cap, fn in (
                ("s14_top_fp16_full", None, lambda: encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))),
                ("s14_Bplus_full", None, lambda: encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
                ("s14_C1_full", None, lambda: encode_stage8_subspace_bank(sps, covs, budget_bytes=None, solver="rtn")),
                ("s14_S2_full", None, lambda: encode_stage8_subspace_bank(sps, covs, budget_bytes=None, solver="gptq")),
                ("s14_C1_32k", 32 * 1024, lambda: encode_stage8_subspace_bank(sps, covs, budget_bytes=32 * 1024, solver="rtn")),
                ("s14_S2_32k", 32 * 1024, lambda: encode_stage8_subspace_bank(sps, covs, budget_bytes=32 * 1024, solver="gptq")),
            ):
                e = fn()
                ld = load_class_bank(e["payload"], device)
                sc, mp = score_multiscale_bank(t_t, ld, device)
                met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
                cat_r.append(_metric_row_base(ds, cat, "s14_robustness", arm_n, "32k" if cap else "full", e["raw_bytes"], 0, e["feasible"], met))
            ckpt_s14.save(uid, kspec, cat_r)
            s14_rows.extend(cat_r)
            del bf, tf, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
        _write_csv(s2_dir / "stage8_s2_dinov2_s14_dev27.csv", s14_rows)
        del enc_s14
        torch.cuda.empty_cache()
        encoder_b14 = load_dinov2_encoder("b14", device, max_block=8)

    # Optional sub-pass B: AD 2 test_public 128k unquantized FP32 same-rank control (resolves S2@128k -0.241 pp audit)
    ad2_128k_rows: list[dict[str, Any]] = []
    if run_ad2_128k_fp32:
        print("\n  [2H] Running MVTec AD 2 test_public 128k same-rank FP32 control...", flush=True)
        ad2_dir = ensure_dataset("mvtec_ad2", datasets_dir, delete_archive=True)
        for cat in DATASET_SOURCES["mvtec_ad2"]["categories"]:
            sp = load_mvtec_ad2_split(ad2_dir, cat)
            tmp_mm = Path("/content/tmp_stage8_ad2_128k") / cat
            shutil.rmtree(tmp_mm, ignore_errors=True)
            bf, tf = _extract_split_tokens(
                sp["splits"]["build"]["paths"], sp["splits"]["test_public"]["paths"], encoder_b14, device, "full-frame", tmp_mm, batch_size=4
            )
            b_t = [bf["sub_392"], bf["sub_784"]]
            t_t = [tf["sub_392"], tf["sub_784"]]
            sps = [fit_pca_spectrum(t, device=device) for t in b_t]
            covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
            ev = ExtendedLocalization(sp["masks"]).on_device(device)
            enc_s2_128 = encode_stage8_subspace_bank(sps, covs, budget_bytes=128 * 1024, solver="gptq")
            enc_c0_128 = encode_stage8_subspace_bank(sps, covs, budget_bytes=128 * 1024, transform="dct_2d", solver="rtn")
            cols_128 = enc_s2_128["cols_per_scale"]
            # Exact FP32 basis with identical minor column counts as 128k INT4
            fp32_heads = []
            for spec, m_c in zip(sps, cols_128, strict=True):
                u_m = spec.evecs[:, spec.dim - m_c :].to(device=device, dtype=torch.float32)
                fp32_heads.append({"mu": spec.mu.to(device=device, dtype=torch.float32), "Q": u_m, "side": "minor", "dim": spec.dim, "m": m_c, "codec": "fp32"})
            sc_f, mp_f = score_multiscale_bank(t_t, {"header": {"sw": [0.4, 0.6]}, "heads": fp32_heads}, device)
            met_f = evaluate_predictions(sp["labels"], sp["masks"], sc_f, mp_f, device, evaluator=ev)
            ad2_128k_rows.append(_metric_row_base("mvtec_ad2", cat, "ad2_128k_ctrl", "fp32_same_rank_128k", "128k", 0, 0, True, met_f, extra={"cols_392": cols_128[0], "cols_784": cols_128[1]}))
            for lbl_a, enc_a in (("C0_128k", enc_c0_128), ("S2_128k", enc_s2_128)):
                ld_a = load_class_bank(enc_a["payload"], device)
                sc_a, mp_a = score_multiscale_bank(t_t, ld_a, device)
                met_a = evaluate_predictions(sp["labels"], sp["masks"], sc_a, mp_a, device, evaluator=ev)
                ad2_128k_rows.append(_metric_row_base("mvtec_ad2", cat, "ad2_128k_ctrl", lbl_a, "128k", enc_a["raw_bytes"], enc_a["slack_bytes"], True, met_a, extra={"cols_392": cols_128[0], "cols_784": cols_128[1]}))
            del bf, tf, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
        _write_csv(s2_dir / "stage8_ad2_128k_fp32_control.csv", ad2_128k_rows)

    # Lock frozen Table 8 settings + Blind protocol BEFORE Session 3!
    lock_doc = {
        "protocol_version": STAGE8_PROTOCOL_VERSION,
        "locked_from": "Dev-27 equal-dataset macro ONLY (zero external/blind peeking)",
        "runtime": get_runtime_fingerprint(),
        "locked_pq_k_by_budget": locked_pq_k,
        "locked_single_scale": best_single_scale,
        "primary_blind_budget_ad2_private": "64k",
        "primary_blind_arm_ad2_private": "S2_gptq_int4",
        "primary_metric": "aupro_05_all_regions",
        "equivalence_margin_pp": 0.50,
        "confirmatory_family_kolektor": [
            "S2_64k_vs_C1_64k",
            "S2_64k_vs_CoresetINT8_64k",
            "S2_64k_vs_CoresetPQ_64k",
        ],
    }
    lock_path = out_dir / "session3_blind_and_external" / "stage8_blind_lock_manifest.json"
    lock_sha = _write_json(lock_path, lock_doc)
    print(f"=== [SESSION 1+2 COMPLETE] Locked manifest SHA-256={lock_sha[:16]}... ===", flush=True)
    return lock_doc


# ---------------------------------------------------------------------------
# SESSION 3A: Frozen Table 8 External (MPDD, LOCO, AD2 public)
# ---------------------------------------------------------------------------


def run_session3_external(
    drive_out: Path,
    datasets_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
) -> None:
    s3_root = out_dir / "session3_blind_and_external"
    lock_p = s3_root / "stage8_blind_lock_manifest.json"
    if not lock_p.is_file():
        raise FileNotFoundError(f"Missing {lock_p}: run --mode session1_2 first to lock Table 8 configs on Dev-27!")
    lock_doc = json.loads(lock_p.read_text(encoding="utf-8"))
    locked_pq_k = lock_doc["locked_pq_k_by_budget"]
    best_ss = lock_doc["locked_single_scale"]
    ss_idx = 0 if best_ss == "392" else 1

    ext_dir = s3_root / "external_frozen_table8"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session3_external")
    encoder = load_dinov2_encoder("b14", device, max_block=8)

    print("\n=== [SESSION 3A] Frozen Table 8 External (MPDD, MVTec LOCO, AD2 public) ===", flush=True)
    all_rows: list[dict[str, Any]] = []

    for ds_name in ("mpdd", "mvtec_loco", "mvtec_ad2"):
        ds_dir = ensure_dataset(ds_name, datasets_dir, delete_archive=True)
        for cat in DATASET_SOURCES[ds_name]["categories"]:
            uid = f"ext_t8__{ds_name}__{cat}"
            kspec = {"lock_sha": _sha256_file(lock_p), "dataset": ds_name, "category": cat, "v": 2}
            cached = ckpt.load(uid, kspec)
            if cached is not None:
                all_rows.extend(cached)
                continue

            print(f"  [EXT] {ds_name}/{cat}...", flush=True)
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

            tmp_mm = Path("/content/tmp_stage8_ext") / f"{ds_name}__{cat}"
            shutil.rmtree(tmp_mm, ignore_errors=True)
            bf, tf = _extract_split_tokens(build_paths, test_paths, encoder, device, "full-frame", tmp_mm, batch_size=4)
            b_t = [bf["sub_392"], bf["sub_784"]]
            t_t = [tf["sub_392"], tf["sub_784"]]
            sps = [fit_pca_spectrum(t, device=device) for t in b_t]
            covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
            ord_bank, pool_meta = _prepare_shared_coreset_tokens(b_t, max_select=7500, device=device, seed=STAGE8_ROOT_SEED)

            # Build all frozen banks ONCE per category
            lw_fits = [fit_ledoit_wolf_cov_f64(t, device=device) for t in b_t]
            lw_mus = [x[0] for x in lw_fits]
            lw_sigmas = [x[1] for x in lw_fits]

            banks: list[tuple[str, str, str, int, int, bool, Any]] = []
            e_m0 = encode_mean_only_bank(sps)
            banks.append(("mean_only", "floor_3k", "mean_only", e_m0["raw_bytes"], 0, True, e_m0["payload"]))
            e_dg = encode_diag_lw_bank(lw_mus, lw_sigmas)
            banks.append(("diag_lw", "floor_6k", "diag_lw", e_dg["raw_bytes"], 0, True, e_dg["payload"]))
            e_mh = encode_full_mahalanobis_lw_bank(lw_mus, lw_sigmas)
            banks.append(("full_mahalanobis_lw", "full_1156k", "mahal_lw", e_mh["raw_bytes"], 0, True, e_mh["payload"]))

            for b_lbl in ("64k", "128k", "256k"):
                cap = int(BUDGET_CAPS[b_lbl])
                e_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="gptq")
                banks.append(("S2_gptq_int4", b_lbl, "sc3b", e_s2["raw_bytes"], e_s2["slack_bytes"], e_s2["feasible"], load_class_bank(e_s2["payload"], device)))
                if b_lbl == "64k":
                    e_ts1 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, side_mode="top", transform="left_dct", solver="rtn", use_s1_clip=True)
                    banks.append(("top_left_dct_s1", b_lbl, "sc3b", e_ts1["raw_bytes"], e_ts1["slack_bytes"], e_ts1["feasible"], load_class_bank(e_ts1["payload"], device)))
                    e_ts2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, side_mode="top", transform="left_dct", solver="gptq", gamma=S2_GAMMA)
                    banks.append(("top_left_dct_s2", b_lbl, "sc3b", e_ts2["raw_bytes"], e_ts2["slack_bytes"], e_ts2["feasible"], load_class_bank(e_ts2["payload"], device)))
                e_bp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap))
                banks.append(("Bplus_int8", b_lbl, "sc3b", e_bp["raw_bytes"], cap - e_bp["raw_bytes"], e_bp["feasible"], load_class_bank(e_bp["payload"], device)))
                e_ci = encode_coreset_int8_bank(ord_bank, budget_bytes=cap, codec="int8", pool_meta=pool_meta)
                banks.append(("coreset_int8", b_lbl, "coreset", e_ci["raw_bytes"], e_ci["slack_bytes"], e_ci["feasible"], load_coreset_bank(e_ci["payload"], device)))
                k_c = int(locked_pq_k[b_lbl])
                e_pq = encode_coreset_pq_bank(ord_bank, budget_bytes=cap, m_sub=32, k_centroids=k_c, device=device, pool_meta=pool_meta)
                banks.append((f"coreset_pq_K{k_c}", b_lbl, "pq", e_pq["raw_bytes"], e_pq["slack_bytes"], e_pq["feasible"], load_coreset_pq_bank(e_pq["payload"], device)))
                e_rp = encode_rp_pca_bank(b_t, budget_bytes=cap, device=device)
                banks.append(("rp_pca_fp16", b_lbl, "rp", e_rp["raw_bytes"], e_rp["slack_bytes"], e_rp["feasible"], load_rp_pca_bank(e_rp["payload"], device)))
                e_ss = encode_stage8_subspace_bank([sps[ss_idx]], [covs[ss_idx]], budget_bytes=cap, scale_weights=(1.0,), solver="gptq")
                banks.append((f"single_{best_ss}_S2", b_lbl, "single", e_ss["raw_bytes"], e_ss["slack_bytes"], e_ss["feasible"], load_class_bank(e_ss["payload"], device)))

            evs = {sn: ExtendedLocalization(sp["masks"][km]).on_device(device) for sn, km in subset_masks}
            cat_rows: list[dict[str, Any]] = []
            for arm_n, b_lbl, kind, rb, sb, feas, ld in banks:
                if kind == "sc3b":
                    sc, mp = score_multiscale_bank(t_t, ld, device)
                elif kind == "mean_only":
                    sc, mp = score_mean_only_bank(t_t, ld, device)
                elif kind == "diag_lw":
                    sc, mp = score_diag_lw_bank(t_t, ld, device)
                elif kind == "mahal_lw":
                    sc, mp = score_full_mahalanobis_lw_bank(t_t, ld, device)
                elif kind == "coreset":
                    sc, mp = score_coreset_bank(t_t, ld, device)
                elif kind == "pq":
                    sc, mp = score_coreset_pq_bank(t_t, ld, device)
                elif kind == "rp":
                    sc, mp = score_rp_pca_bank(t_t, ld, device)
                else:
                    sc, mp = score_multiscale_bank([t_t[ss_idx]], ld, device)
                for sub_name, km in subset_masks:
                    idx_t = torch.as_tensor(km, device=device)
                    met = evaluate_predictions(sp["labels"][km], sp["masks"][km], sc[idx_t], mp[idx_t], device, evaluator=evs[sub_name])
                    cat_rows.append(_metric_row_base(ds_name, cat, "external_frozen_table8", arm_n, b_lbl, rb, sb, feas, met, extra={"subset": sub_name}))
            ckpt.save(uid, kspec, cat_rows)
            all_rows.extend(cat_rows)
            del bf, tf, b_t, t_t, ord_bank, banks, evs
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()

    _write_csv(ext_dir / "stage8_external_frozen_table8.csv", all_rows)
    print(f"=== [SESSION 3A COMPLETE] Saved {len(all_rows)} rows ===", flush=True)


# ---------------------------------------------------------------------------
# SESSION 3B: MVTec AD 2 test_private & test_private_mixed Official S2 Submission
# ---------------------------------------------------------------------------


def run_session3_ad2_private(
    datasets_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    s3_root = out_dir / "session3_blind_and_external"
    lock_p = s3_root / "stage8_blind_lock_manifest.json"
    if not lock_p.is_file():
        raise FileNotFoundError(f"Missing {lock_p}: run --mode session1_2 first!")
    lock_doc = json.loads(lock_p.read_text(encoding="utf-8"))
    b_lbl = str(lock_doc["primary_blind_budget_ad2_private"])
    cap = BUDGET_CAPS[b_lbl]

    sub_out = s3_root / "mvtec_ad2_private_s2"
    stage_dir = Path("/content/tmp_stage8_ad2_priv_export") / f"S2_{b_lbl}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    sub_out.mkdir(parents=True, exist_ok=True)

    ad2_dir = ensure_dataset("mvtec_ad2", datasets_dir, delete_archive=True)
    encoder = load_dinov2_encoder("b14", device, max_block=8)
    print(f"\n=== [SESSION 3B] MVTec AD 2 Official Private Export: S2 @{b_lbl} ===", flush=True)

    per_cat_audit: list[dict[str, Any]] = []
    for cat in DATASET_SOURCES["mvtec_ad2"]["categories"]:
        print(f"  [AD2-PRIV] {cat}...", flush=True)
        sp = load_mvtec_ad2_split(ad2_dir, cat)
        tmp_mm = Path("/content/tmp_stage8_ad2_priv") / cat
        shutil.rmtree(tmp_mm, ignore_errors=True)

        bf = extract_single_pass_features(sp["splits"]["build"]["paths"], encoder, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
        vf = extract_single_pass_features(sp["splits"]["calibration"]["paths"], encoder, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "val")
        b_t = [bf["sub_392"], bf["sub_784"]]
        sps = [fit_pca_spectrum(t, device=device) for t in b_t]
        covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]

        enc_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="gptq")
        ld_s2 = load_class_bank(enc_s2["payload"], device)
        _, v_mp = score_multiscale_bank([vf["sub_392"], vf["sub_784"]], ld_s2, device)
        thr = float(np.quantile(v_mp.detach().cpu().numpy().ravel(), 0.995))

        counts_exported: dict[str, int] = {}
        for sname in ("test_private", "test_private_mixed"):
            paths_s = sp["splits"][sname]["paths"]
            if not paths_s:
                counts_exported[sname] = 0
                continue
            sf = extract_single_pass_features(paths_s, encoder, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / sname)
            _, s_mp = score_multiscale_bank([sf["sub_392"], sf["sub_784"]], ld_s2, device)
            mp_np = s_mp.detach().cpu().numpy()
            if not np.isfinite(mp_np).all():
                raise ValueError(f"Non-finite maps detected for mvtec_ad2/{cat}/{sname}")
            written = export_mvtec_ad2_tiff_maps(
                mp_np,
                paths_s,
                stage_dir / "anomaly_images" / cat / sname,
                binarize_threshold=thr,
                bin_out_dir=stage_dir / "anomaly_images_thresholded" / cat / sname,
            )
            counts_exported[sname] = len(written)
            del sf

        per_cat_audit.append({
            "category": cat,
            "bank_raw_bytes": enc_s2["raw_bytes"],
            "bank_sha256": enc_s2["payload_sha256"],
            "val_thr_995": thr,
            "exported_counts": counts_exported,
        })
        del bf, vf
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()

    tar_out = sub_out / f"mvtec_ad2_submission_S2_{b_lbl}.tar.gz"
    with tarfile.open(tar_out, "w:gz") as tf_out:
        tf_out.add(stage_dir, arcname=".")
    tar_sha = _sha256_file(tar_out)
    shutil.rmtree(stage_dir, ignore_errors=True)

    manifest = {
        "protocol_version": STAGE8_PROTOCOL_VERSION,
        "pre_lock_manifest_sha256": _sha256_file(lock_p),
        "arm": f"S2_{b_lbl}",
        "archive_file": tar_out.name,
        "archive_bytes": tar_out.stat().st_size,
        "archive_sha256": tar_sha,
        "categories": per_cat_audit,
    }
    _write_json(sub_out / "ad2_private_s2_submission_manifest.json", manifest)
    print(f"=== [SESSION 3B COMPLETE] Packaged {tar_out.name} ({tar_out.stat().st_size / (1024**2):.1f} MiB, SHA-256={tar_sha[:16]}...) ===", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# SESSION 3C: Pre-Locked Public Holdout KolektorSDD2 (Double-Lock + 10k Boot)
# ---------------------------------------------------------------------------


def run_session3_kolektor(
    datasets_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    s3_root = out_dir / "session3_blind_and_external"
    lock_p = s3_root / "stage8_blind_lock_manifest.json"
    if not lock_p.is_file():
        raise FileNotFoundError(f"Missing {lock_p}: run --mode session1_2 first!")
    lock_doc = json.loads(lock_p.read_text(encoding="utf-8"))
    locked_pq_k = lock_doc["locked_pq_k_by_budget"]
    best_ss = lock_doc["locked_single_scale"]
    ss_idx = 0 if best_ss == "392" else 1

    kol_out = s3_root / "kolektorsdd2_prelocked"
    kol_out.mkdir(parents=True, exist_ok=True)
    print("\n=== [SESSION 3C] Pre-Locked Public Holdout: KolektorSDD2 ===", flush=True)

    kol_dir = ensure_kolektorsdd2(datasets_dir, delete_archive=True)
    sp = load_kolektorsdd2_split(kol_dir, max_build=128, seed=STAGE8_ROOT_SEED)
    pre_lock = {
        "protocol_version": STAGE8_PROTOCOL_VERSION,
        "stage8_blind_lock_sha256": _sha256_file(lock_p),
        "dataset": "kolektorsdd2",
        "label_type": "PRE_LOCKED_EXTERNAL_HOLDOUT_UNSEEN_BY_S2",
        "provenance_note": "Legacy SC203 v2 was previously evaluated on KolektorSDD2; Stage 7 S2 and Stage 8 Table 8 baselines were never evaluated or tuned on KolektorSDD2.",
        "n_build": len(sp["build_paths"]),
        "n_test": len(sp["test_paths"]),
        "split_digest": sp["split_digest"],
    }
    _write_json(kol_out / "kolektor_pre_inference_lock.json", pre_lock)

    encoder = load_dinov2_encoder("b14", device, max_block=8)
    tmp_mm = Path("/content/tmp_stage8_kolektor")
    shutil.rmtree(tmp_mm, ignore_errors=True)
    bf, tf = _extract_split_tokens(sp["build_paths"], sp["test_paths"], encoder, device, "full-frame", tmp_mm)
    b_t = [bf["sub_392"], bf["sub_784"]]
    t_t = [tf["sub_392"], tf["sub_784"]]
    sps = [fit_pca_spectrum(t, device=device) for t in b_t]
    covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
    ord_bank, pool_meta = _prepare_shared_coreset_tokens(b_t, max_select=7500, device=device, seed=STAGE8_ROOT_SEED)

    # Step 1: Inference ONLY -> hash & persist predictions BEFORE touching test labels/masks!
    pred_maps: dict[str, np.ndarray] = {}
    pred_scores: dict[str, np.ndarray] = {}
    bank_meta: dict[str, dict[str, Any]] = {}

    def _run_arm(key: str, arm_n: str, b_lbl: str, raw_b: int, slack_b: int, feas: bool, b_sha: str, sc: torch.Tensor, mp: torch.Tensor) -> None:
        mp_np = mp.detach().cpu().numpy().astype(np.float32)
        sc_np = sc.detach().cpu().numpy().astype(np.float64)
        pred_maps[key] = mp_np
        pred_scores[key] = sc_np
        bank_meta[key] = {
            "arm": arm_n,
            "budget": b_lbl,
            "raw_bytes": int(raw_b),
            "slack_bytes": int(slack_b),
            "feasible": bool(feas),
            "bank_sha256": b_sha,
            "pred_map_sha256": sha256(mp_np.tobytes()).hexdigest(),
        }

    e_fp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))
    sc, mp = score_multiscale_bank(t_t, load_class_bank(e_fp["payload"], device), device)
    _run_arm("top_fp16_full", "top_fp16", "full", e_fp["raw_bytes"], 0, True, e_fp["payload_sha256"], sc, mp)

    lw_fits_k = [fit_ledoit_wolf_cov_f64(t, device=device) for t in b_t]
    lw_mus_k = [x[0] for x in lw_fits_k]
    lw_sigmas_k = [x[1] for x in lw_fits_k]
    e_m0_k = encode_mean_only_bank(sps)
    sc, mp = score_mean_only_bank(t_t, e_m0_k["payload"], device)
    _run_arm("mean_only", "mean_only", "floor_3k", e_m0_k["raw_bytes"], 0, True, e_m0_k["payload_sha256"], sc, mp)
    e_dg_k = encode_diag_lw_bank(lw_mus_k, lw_sigmas_k)
    sc, mp = score_diag_lw_bank(t_t, e_dg_k["payload"], device)
    _run_arm("diag_lw", "diag_lw", "floor_6k", e_dg_k["raw_bytes"], 0, True, e_dg_k["payload_sha256"], sc, mp)
    e_mh_k = encode_full_mahalanobis_lw_bank(lw_mus_k, lw_sigmas_k)
    sc, mp = score_full_mahalanobis_lw_bank(t_t, e_mh_k["payload"], device)
    _run_arm("full_mahal_lw", "full_mahalanobis_lw", "full_1156k", e_mh_k["raw_bytes"], 0, True, e_mh_k["payload_sha256"], sc, mp)

    for b_lbl in ("64k", "128k", "256k", "full"):
        cap = BUDGET_CAPS[b_lbl]
        e_bp = encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap))
        sc, mp = score_multiscale_bank(t_t, load_class_bank(e_bp["payload"], device), device)
        _run_arm(f"Bplus_{b_lbl}", "Bplus_int8", b_lbl, e_bp["raw_bytes"], (cap - e_bp["raw_bytes"]) if cap else 0, e_bp["feasible"], e_bp["payload_sha256"], sc, mp)

        e_c1 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="rtn")
        sc, mp = score_multiscale_bank(t_t, load_class_bank(e_c1["payload"], device), device)
        _run_arm(f"C1_{b_lbl}", "C1_left_dct_rtn", b_lbl, e_c1["raw_bytes"], e_c1["slack_bytes"], e_c1["feasible"], e_c1["payload_sha256"], sc, mp)

        e_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, solver="gptq")
        sc, mp = score_multiscale_bank(t_t, load_class_bank(e_s2["payload"], device), device)
        _run_arm(f"S2_{b_lbl}", "S2_gptq_int4", b_lbl, e_s2["raw_bytes"], e_s2["slack_bytes"], e_s2["feasible"], e_s2["payload_sha256"], sc, mp)

        if b_lbl == "64k":
            e_ts1 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, side_mode="top", transform="left_dct", solver="rtn", use_s1_clip=True)
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_ts1["payload"], device), device)
            _run_arm("top_s1_64k", "top_left_dct_s1", b_lbl, e_ts1["raw_bytes"], e_ts1["slack_bytes"], e_ts1["feasible"], e_ts1["payload_sha256"], sc, mp)

            e_ts2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, side_mode="top", transform="left_dct", solver="gptq", gamma=S2_GAMMA)
            sc, mp = score_multiscale_bank(t_t, load_class_bank(e_ts2["payload"], device), device)
            _run_arm("top_s2_64k", "top_left_dct_s2", b_lbl, e_ts2["raw_bytes"], e_ts2["slack_bytes"], e_ts2["feasible"], e_ts2["payload_sha256"], sc, mp)

        if cap is not None:
            e_ci = encode_coreset_int8_bank(ord_bank, budget_bytes=cap, codec="int8", pool_meta=pool_meta)
            sc, mp = score_coreset_bank(t_t, load_coreset_bank(e_ci["payload"], device), device)
            _run_arm(f"coreset_int8_{b_lbl}", "coreset_int8", b_lbl, e_ci["raw_bytes"], e_ci["slack_bytes"], e_ci["feasible"], e_ci["payload_sha256"], sc, mp)

            k_c = int(locked_pq_k[b_lbl])
            e_pq = encode_coreset_pq_bank(ord_bank, budget_bytes=cap, m_sub=32, k_centroids=k_c, device=device, pool_meta=pool_meta)
            sc, mp = score_coreset_pq_bank(t_t, load_coreset_pq_bank(e_pq["payload"], device), device)
            _run_arm(f"coreset_pq_{b_lbl}", f"coreset_pq_K{k_c}", b_lbl, e_pq["raw_bytes"], e_pq["slack_bytes"], e_pq["feasible"], e_pq["payload_sha256"], sc, mp)

            e_rp = encode_rp_pca_bank(b_t, budget_bytes=cap, device=device)
            sc, mp = score_rp_pca_bank(t_t, load_rp_pca_bank(e_rp["payload"], device), device)
            _run_arm(f"rp_pca_{b_lbl}", "rp_pca_fp16", b_lbl, e_rp["raw_bytes"], e_rp["slack_bytes"], e_rp["feasible"], e_rp["payload_sha256"], sc, mp)

            e_ss = encode_stage8_subspace_bank([sps[ss_idx]], [covs[ss_idx]], budget_bytes=cap, scale_weights=(1.0,), solver="gptq")
            sc, mp = score_multiscale_bank([t_t[ss_idx]], load_class_bank(e_ss["payload"], device), device)
            _run_arm(f"single_{b_lbl}", f"single_{best_ss}_S2", b_lbl, e_ss["raw_bytes"], e_ss["slack_bytes"], e_ss["feasible"], e_ss["payload_sha256"], sc, mp)

    # Post-inference lock BEFORE opening labels!
    post_lock_sha = _write_json(kol_out / "kolektor_post_inference_lock.json", bank_meta)
    print(f"  [LOCKED PREDICTIONS] post_lock SHA-256={post_lock_sha[:16]}... Now scoring labels.", flush=True)

    # Step 2: Score predictions against GT labels/masks + 10k paired bootstrap
    labels = sp["test_labels"]
    masks = sp["test_masks"]
    ev = ExtendedLocalization(masks).on_device(device)
    rows: list[dict[str, Any]] = []
    for key, meta in bank_meta.items():
        met = evaluate_predictions(labels, masks, pred_scores[key], pred_maps[key], device, evaluator=ev)
        rows.append(_metric_row_base("kolektorsdd2", "kolektorsdd2", "prelocked_holdout", meta["arm"], meta["budget"], meta["raw_bytes"], meta["slack_bytes"], meta["feasible"], met))
    _write_csv(kol_out / "kolektorsdd2_results.csv", rows)

    contrasts = [
        ("S2_64k_vs_C1_64k", "S2_64k", "C1_64k"),
        ("S2_64k_vs_Bplus_64k", "S2_64k", "Bplus_64k"),
        ("S2_64k_vs_TopS1_64k", "S2_64k", "top_s1_64k"),
        ("S2_64k_vs_TopS2_64k", "S2_64k", "top_s2_64k"),
        ("S2_64k_vs_DiagLW", "S2_64k", "diag_lw"),
        ("S2_64k_vs_FullMahalLW", "S2_64k", "full_mahal_lw"),
        ("S2_64k_vs_CoresetINT8_64k", "S2_64k", "coreset_int8_64k"),
        ("S2_64k_vs_CoresetPQ_64k", "S2_64k", "coreset_pq_64k"),
        ("S2_64k_vs_RPPCA_64k", "S2_64k", "rp_pca_64k"),
        ("S2_64k_vs_Single_64k", "S2_64k", "single_64k"),
        ("S2_full_vs_top_fp16_full", "S2_full", "top_fp16_full"),
        ("Bplus_full_vs_top_fp16_full", "Bplus_full", "top_fp16_full"),
        ("Bplus_256k_vs_CoresetPQ_256k", "Bplus_256k", "coreset_pq_256k"),
    ]
    boots: list[dict[str, Any]] = []
    for c_i, (cname, ka, kb) in enumerate(contrasts):
        b = paired_image_bootstrap(
            [{"category": "kolektorsdd2", "masks": masks, "labels": labels, "maps_a": pred_maps[ka], "maps_b": pred_maps[kb]}],
            n_resamples=n_bootstrap,
            seed=STAGE8_ROOT_SEED + 50 * c_i,
        )
        s_pp = b["macro_samples_pp"]
        boots.append({
            "contrast": cname,
            "key_a": ka,
            "key_b": kb,
            "boot_mean_pp": float(b["macro_delta_mean_pp"]),
            "ci95_low_pp": float(b["macro_ci95_low_pp"]),
            "ci95_high_pp": float(b["macro_ci95_high_pp"]),
            "bonf_k3_low_pp": float(np.percentile(s_pp, 100.0 * (0.025 / 3.0))),
            "bonf_k3_high_pp": float(np.percentile(s_pp, 100.0 * (1.0 - 0.025 / 3.0))),
        })
    _write_json(kol_out / "kolektorsdd2_bootstrap.json", boots)
    del bf, tf, ev
    shutil.rmtree(tmp_mm, ignore_errors=True)
    torch.cuda.empty_cache()
    print("=== [SESSION 3C COMPLETE] ===", flush=True)
    return {"post_lock_sha256": post_lock_sha, "n_rows": len(rows), "bootstrap": boots}


# ---------------------------------------------------------------------------
# SESSION 4: MVTec Full-Frame Audit + Heatmaps + Multi-Class L4/CPU Profiling
# ---------------------------------------------------------------------------


def _save_comparison_heatmap(
    img_path: Path,
    gt_mask: np.ndarray,
    maps_dict: dict[str, np.ndarray],
    out_png: Path,
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))

    keys = list(maps_dict.keys())
    has_diff = ("S2_64k" in maps_dict and "C0_64k" in maps_dict)
    n_cols = 2 + len(keys) + (1 if has_diff else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(2.6 * n_cols, 2.9), dpi=160)
    fig.suptitle(title, fontsize=10)

    axes[0].imshow(rgb)
    axes[0].set_title("Input", fontsize=8)
    axes[1].imshow(rgb)
    axes[1].imshow(np.ma.masked_where(~gt_mask, gt_mask), cmap="autumn", alpha=0.65)
    axes[1].set_title("GT Mask", fontsize=8)

    # Shared color scale across all anomaly maps (1st–99.5th percentile of FP16 reference)
    ref_m = maps_dict[keys[0]]
    vmin = float(np.percentile(ref_m, 1.0))
    vmax = float(np.percentile(ref_m, 99.5))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    for idx_k, k in enumerate(keys):
        im_h = axes[2 + idx_k].imshow(maps_dict[k], cmap="magma", vmin=vmin, vmax=vmax)
        axes[2 + idx_k].set_title(k, fontsize=8)
        if idx_k == len(keys) - 1:
            fig.colorbar(im_h, ax=axes[2 + idx_k], fraction=0.046, pad=0.04)

    if has_diff:
        diff = maps_dict["S2_64k"] - maps_dict["C0_64k"]
        dlim = max(float(np.percentile(np.abs(diff), 99.0)), 1e-6)
        im_d = axes[-1].imshow(diff, cmap="coolwarm", vmin=-dlim, vmax=dlim)
        axes[-1].set_title("S2 - C0", fontsize=8)
        fig.colorbar(im_d, ax=axes[-1], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_session4(
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    s4_dir = out_dir / "session4_mvtec_ff_viz_profile"
    viz_dir = s4_dir / "heatmaps"
    s4_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session4_mvtec_ff")

    print("\n=== [SESSION 4] MVTec Full-Frame Audit + Heatmaps + L4/CPU Profiling ===", flush=True)

    # 4A. Exact GT center-crop loss audit on all 15 MVTec AD classes (CPU)
    crop_audit_rows = [
        compute_mvtec_crop_loss_audit(datasets_dir / "mvtec_ad", manifests_dir / "mvtec_ad" / f"{cat}.json")
        for cat in DEV_MVTEC_CATS
    ]
    _write_csv(s4_dir / "mvtec_center_crop_gt_loss_audit.csv", crop_audit_rows)

    # 4B. MVTec-15 full-frame evaluation
    encoder = load_dinov2_encoder("b14", device, max_block=8)
    ff_rows: list[dict[str, Any]] = []
    for cat in DEV_MVTEC_CATS:
        uid = f"mvtec_ff__{cat}"
        kspec = {"protocol": STAGE8_PROTOCOL_VERSION, "cat": cat, "pp": "full-frame"}
        cached = ckpt.load(uid, kspec)
        if cached is not None:
            ff_rows.extend(cached)
            continue
        print(f"  [MVTec-FF] {cat}...", flush=True)
        sp = load_mvtec_full_frame_split(datasets_dir / "mvtec_ad", manifests_dir / "mvtec_ad" / f"{cat}.json")
        tmp_mm = Path("/content/tmp_stage8_ff") / cat
        shutil.rmtree(tmp_mm, ignore_errors=True)
        bf, tf = _extract_split_tokens(sp["splits"]["build"]["paths"], sp["splits"]["test"]["paths"], encoder, device, "full-frame", tmp_mm)
        b_t = [bf["sub_392"], bf["sub_784"]]
        t_t = [tf["sub_392"], tf["sub_784"]]
        sps = [fit_pca_spectrum(t, device=device) for t in b_t]
        covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
        ev = ExtendedLocalization(sp["masks"]).on_device(device)

        cat_r: list[dict[str, Any]] = []
        arms_ff = [
            ("top_fp16", "full", encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))),
            ("top_int8", "256k", encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="int8", budget_bytes=256 * 1024))),
            ("Bplus_int8", "full", encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
            ("Bplus_int8", "256k", encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024))),
            ("C0_2ddct_int4", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, transform="dct_2d", solver="rtn")),
            ("S2_gptq_int4", "full", encode_stage8_subspace_bank(sps, covs, budget_bytes=None, solver="gptq")),
            ("S2_gptq_int4", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, solver="gptq")),
        ]
        for arm_n, b_lbl, enc_a in arms_ff:
            ld_a = load_class_bank(enc_a["payload"], device)
            sc_a, mp_a = score_multiscale_bank(t_t, ld_a, device)
            met_a = evaluate_predictions(sp["labels"], sp["masks"], sc_a, mp_a, device, evaluator=ev)
            cat_r.append(_metric_row_base("mvtec_ad_fullframe", cat, "mvtec_ff_audit", arm_n, b_lbl, enc_a["raw_bytes"], 0, enc_a["feasible"], met_a))
        ckpt.save(uid, kspec, cat_r)
        ff_rows.extend(cat_r)
        del bf, tf, ev
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
    _write_csv(s4_dir / "mvtec_fullframe_results.csv", ff_rows)

    # 4C. Rule-based qualitative heatmaps (VisA pcb3 small/gain, MVTec screw/bottle, normal FP)
    viz_cases = [("visa", "pcb3"), ("mvtec_ad", "bottle"), ("mvtec_ad", "screw")]
    for ds, cat in viz_cases:
        sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8_viz") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)
        bf, tf = _extract_split_tokens(sp["splits"]["build"]["paths"], sp["splits"]["test"]["paths"], encoder, device, sp["preprocessing"], tmp_mm)
        b_t = [bf["sub_392"], bf["sub_784"]]
        t_t = [tf["sub_392"], tf["sub_784"]]
        sps = [fit_pca_spectrum(t, device=device) for t in b_t]
        covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]

        viz_arms = {
            "FP16_full": encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None)),
            "Bplus_256k": encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)),
            "top_256k": encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="int8", budget_bytes=256 * 1024)),
            "C0_64k": encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, transform="dct_2d", solver="rtn"),
            "S2_64k": encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, solver="gptq"),
        }
        arm_maps = {}
        for k_v, e_v in viz_arms.items():
            _, mp_v = score_multiscale_bank(t_t, load_class_bank(e_v["payload"], device), device)
            arm_maps[k_v] = mp_v.detach().cpu().numpy()

        # Pre-specified deterministic image selection:
        #   1) Smallest non-empty defect image (small-defect showcase)
        #   2) Highest-score normal image under C0_64k (normal FP showcase)
        masks = sp["masks"]
        labels = sp["labels"]
        def_idx = [i for i in range(len(labels)) if labels[i] == 1 and masks[i].any()]
        if def_idx:
            i_small = min(def_idx, key=lambda i: int(masks[i].sum()))
            _save_comparison_heatmap(
                sp["splits"]["test"]["paths"][i_small],
                masks[i_small],
                {k: v[i_small] for k, v in arm_maps.items()},
                viz_dir / f"{ds}_{cat}_smallest_defect_idx{i_small}.png",
                f"{ds}/{cat} — Smallest Defect (idx={i_small}, area={int(masks[i_small].sum())} px)",
            )
        norm_idx = [i for i in range(len(labels)) if labels[i] == 0]
        if norm_idx:
            i_fp = max(norm_idx, key=lambda i: float(arm_maps["C0_64k"][i].max()))
            _save_comparison_heatmap(
                sp["splits"]["test"]["paths"][i_fp],
                masks[i_fp],
                {k: v[i_fp] for k, v in arm_maps.items()},
                viz_dir / f"{ds}_{cat}_hardest_normal_idx{i_fp}.png",
                f"{ds}/{cat} — Hardest Normal FP under C0_64k (idx={i_fp})",
            )
        del bf, tf
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()

    # 4D. Multi-Class L4 GPU & CPU Timing Breakdown + Multi-SKU Footprint Table
    print("  [4D] Multi-class L4 GPU + CPU timing breakdown...", flush=True)
    prof_rows: list[dict[str, Any]] = []
    cpu_dev = torch.device("cpu")
    backbone_fp16_bytes = sum(p.numel() * p.element_size() for p in encoder.parameters())

    for ds, cat in PROFILE_PAIRS:
        sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8_prof") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)
        bf = extract_single_pass_features(sp["splits"]["build"]["paths"][:32], encoder, device, sp["preprocessing"], batch_size=8, include_v1_v2=False, memmap_dir=tmp_mm / "b")
        tf = extract_single_pass_features(sp["splits"]["test"]["paths"][:4], encoder, device, sp["preprocessing"], batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "t")
        b_t = [bf["sub_392"], bf["sub_784"]]
        t_one = [tf["sub_392"][:1], tf["sub_784"][:1]]
        sps = [fit_pca_spectrum(t, device=device) for t in b_t]
        covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]

        prof_banks = {
            "top_fp16_full": encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None)),
            "Bplus_256k": encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)),
            "S2_64k": encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, solver="gptq"),
            "S2_full": encode_stage8_subspace_bank(sps, covs, budget_bytes=None, solver="gptq"),
        }

        for target_dev_name, target_dev in (("gpu_l4", device), ("cpu", cpu_dev)):
            for arm_n, enc_p in prof_banks.items():
                # Warmup load + score
                for _ in range(3):
                    ld_w = load_class_bank(enc_p["payload"], target_dev, compute_diagnostics=False)
                    _ = score_multiscale_bank(t_one, ld_w, target_dev)
                load_ms_list, qr_ms_list, score_ms_list = [], [], []
                for _ in range(15):
                    ld_t = load_class_bank(enc_p["payload"], target_dev, compute_diagnostics=False)
                    load_ms_list.append(ld_t["load_ms"])
                    qr_ms_list.append(ld_t["load_breakdown_ms"]["qr_ms"])
                    if target_dev.type == "cuda":
                        torch.cuda.synchronize(target_dev)
                    ts0 = perf_counter()
                    _ = score_multiscale_bank(t_one, ld_t, target_dev)
                    if target_dev.type == "cuda":
                        torch.cuda.synchronize(target_dev)
                    score_ms_list.append((perf_counter() - ts0) * 1000.0)
                prof_rows.append({
                    "dataset": ds,
                    "category": cat,
                    "device": target_dev_name,
                    "cpu_platform": platform.processor() or platform.machine(),
                    "arm": arm_n,
                    "raw_kib": enc_p["raw_bytes"] / 1024.0,
                    "q_vram_kib": ld_t["q_vram_bytes"] / 1024.0,
                    "load_p50_ms": float(np.median(load_ms_list)),
                    "load_p95_ms": float(np.percentile(load_ms_list, 95)),
                    "qr_p50_ms": float(np.median(qr_ms_list)),
                    "score_p50_ms": float(np.median(score_ms_list)),
                    "score_p95_ms": float(np.percentile(score_ms_list, 95)),
                    "shared_backbone_mib": backbone_fp16_bytes / (1024.0**2),
                })
        del bf, tf
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()

    _write_csv(s4_dir / "stage8_multiclass_gpu_cpu_profile.csv", prof_rows)

    # Multi-SKU analytical footprint table
    shared_mib = backbone_fp16_bytes / (1024.0**2)
    sku_table = []
    for n_sku in (1, 10, 100, 1000, 5000):
        sku_table.append({
            "n_skus": n_sku,
            "shared_backbone_mib": shared_mib,
            "top_fp16_full_total_mib": shared_mib + n_sku * (1700.85 / 1024.0),
            "Bplus_full_total_mib": shared_mib + n_sku * (307.78 / 1024.0),
            "Bplus_256k_total_mib": shared_mib + n_sku * (251.77 / 1024.0),
            "S2_full_total_mib": shared_mib + n_sku * (156.12 / 1024.0),
            "S2_64k_total_mib": shared_mib + n_sku * (63.97 / 1024.0),
        })
    _write_csv(s4_dir / "stage8_multi_sku_footprint.csv", sku_table)
    print("=== [SESSION 4 COMPLETE] ===", flush=True)


# ---------------------------------------------------------------------------
# OPTIONAL SESSION 2-RES518: 392+518 Resolution Defense (Dev-27, Additive)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_custom_two_scale_tokens(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    sides: tuple[int, int] = (392, 518),
    batch_size: int = 8,
    memmap_dir: Path | None = None,
) -> list[torch.Tensor]:
    """Extract mean blocks 5..8 tokens at custom (side0, side1) without modifying locked features.py."""
    tf0 = build_transform(sides[0], preprocessing)
    tf1 = build_transform(sides[1], preprocessing)
    n_total = len(paths)
    if memmap_dir is not None:
        memmap_dir.mkdir(parents=True, exist_ok=True)

    mmaps: list[np.memmap | None] = [None, None]
    lists: list[list[torch.Tensor]] = [[], []]
    offset = 0
    for st in range(0, n_total, batch_size):
        chunk = paths[st : st + batch_size]
        bsz = len(chunk)
        imgs0, imgs1 = [], []
        for p in chunk:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                imgs0.append(tf0(rgb))
                imgs1.append(tf1(rgb))
        for s_i, b_list in enumerate((imgs0, imgs1)):
            x = torch.stack(b_list, dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lvls = encoder.forward_intermediates(
                x,
                indices=[5, 6, 7, 8],
                norm=False,
                stop_early=True,
                output_fmt="NLC",
                intermediates_only=True,
            )
            tok = (sum(t.float() for t in lvls) / float(len(lvls))).half().cpu()
            if memmap_dir is not None:
                if mmaps[s_i] is None:
                    mm_p = memmap_dir / f"sub_{sides[s_i]}.fp16"
                    mmaps[s_i] = np.memmap(mm_p, dtype=np.float16, mode="w+", shape=(n_total, *tok.shape[1:]))
                mmaps[s_i][offset : offset + bsz] = tok.numpy()
            else:
                lists[s_i].append(tok)
        offset += bsz

    out: list[torch.Tensor] = []
    for s_i in range(2):
        if mmaps[s_i] is not None:
            mmaps[s_i].flush()
            out.append(torch.from_numpy(mmaps[s_i]))
        else:
            out.append(torch.cat(lists[s_i], dim=0))
    return out


def run_session2_res518(
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Optional Dev-27 resolution defense: 392+518 vs locked 392+784."""
    s2_dir = out_dir / "session2_s2_mechanism_dev27"
    s2_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session2_res518")
    encoder = load_dinov2_encoder("b14", device, max_block=8)
    print("\n=== [SESSION 2-RES518] Dev-27 Resolution Defense (392 + 518) ===", flush=True)

    rows: list[dict[str, Any]] = []
    for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
        uid = f"res518__{ds}__{cat}"
        kspec = {"protocol": STAGE8_PROTOCOL_VERSION, "sides": [392, 518], "dataset": ds, "category": cat}
        cached = ckpt.load(uid, kspec)
        if cached is not None:
            print(f"  [{idx_cat+1:02d}/27] RESUME {ds}/{cat}", flush=True)
            rows.extend(cached)
            continue

        print(f"  [{idx_cat+1:02d}/27] RUN 392+518 {ds}/{cat}...", flush=True)
        sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8_res518") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)
        b_t = _extract_custom_two_scale_tokens(
            sp["splits"]["build"]["paths"], encoder, device, sp["preprocessing"], sides=(392, 518), batch_size=8, memmap_dir=tmp_mm / "build"
        )
        t_t = _extract_custom_two_scale_tokens(
            sp["splits"]["test"]["paths"], encoder, device, sp["preprocessing"], sides=(392, 518), batch_size=8, memmap_dir=tmp_mm / "test"
        )
        sps = [fit_pca_spectrum(t, device=device) for t in b_t]
        covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
        ev = ExtendedLocalization(sp["masks"]).on_device(device)

        cat_r: list[dict[str, Any]] = []
        arms_518 = [
            ("top_fp16", "full", encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))),
            ("Bplus_int8", "full", encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
            ("Bplus_int8", "256k", encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024))),
            ("C1_left_dct_rtn", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, solver="rtn")),
            ("S2_gptq_int4", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, solver="gptq")),
            ("S2_gptq_int4", "full", encode_stage8_subspace_bank(sps, covs, budget_bytes=None, solver="gptq")),
        ]
        for arm_n, b_lbl, enc_a in arms_518:
            ld_a = load_class_bank(enc_a["payload"], device)
            sc_a, mp_a = score_multiscale_bank(t_t, ld_a, device)
            met_a = evaluate_predictions(sp["labels"], sp["masks"], sc_a, mp_a, device, evaluator=ev)
            cat_r.append(_metric_row_base(ds, cat, "res392_518_check", arm_n, b_lbl, enc_a["raw_bytes"], 0, enc_a["feasible"], met_a, extra={"sides": "392+518"}))
        ckpt.save(uid, kspec, cat_r)
        rows.extend(cat_r)
        del b_t, t_t, ev
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()

    _write_csv(s2_dir / "stage8_res392_518_dev27.csv", rows)
    print(f"=== [SESSION 2-RES518 COMPLETE] Saved {len(rows)} rows ===", flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="SC203 Stage 8 Paper Closure Runner")
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "session0",
            "session1_2",
            "session2_res518",
            "session3_external",
            "session3_ad2_private",
            "session3_kolektor",
            "session4",
        ),
    )
    parser.add_argument("--drive-out", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--skip-s14", action="store_true")
    parser.add_argument("--skip-ad2-128k-ctrl", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.drive_out / STAGE8_OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    lock_manifest_path = _resolve_lock_manifest(args.drive_out)
    lock_sha_before = _sha256_file(lock_manifest_path)
    verify_stage4_core_hashes(lock_manifest_path)

    if args.mode == "session0":
        run_session0(args.drive_out, args.datasets_dir, args.manifests_dir, out_dir, device, n_bootstrap=min(args.bootstrap, 2000))
    elif args.mode == "session1_2":
        run_session1_2(
            args.drive_out,
            args.datasets_dir,
            args.manifests_dir,
            out_dir,
            device,
            n_bootstrap=args.bootstrap,
            run_s14=not args.skip_s14,
            run_ad2_128k_fp32=not args.skip_ad2_128k_ctrl,
        )
    elif args.mode == "session2_res518":
        run_session2_res518(args.datasets_dir, args.manifests_dir, out_dir, device)
    elif args.mode == "session3_external":
        run_session3_external(args.drive_out, args.datasets_dir, out_dir, device, n_bootstrap=args.bootstrap)
    elif args.mode == "session3_ad2_private":
        run_session3_ad2_private(args.datasets_dir, out_dir, device)
    elif args.mode == "session3_kolektor":
        run_session3_kolektor(args.datasets_dir, out_dir, device, n_bootstrap=args.bootstrap)
    elif args.mode == "session4":
        run_session4(args.datasets_dir, args.manifests_dir, out_dir, device)

    lock_sha_after = _sha256_file(lock_manifest_path)
    if lock_sha_after != lock_sha_before:
        raise RuntimeError("Stage 4 lock manifest changed during Stage 8 execution!")
    verify_stage4_core_hashes(lock_manifest_path)
    print(f"[STAGE 8 INTEGRITY OK] mode={args.mode}, stage4_lock={lock_sha_after[:16]}...", flush=True)


if __name__ == "__main__":
    main()
