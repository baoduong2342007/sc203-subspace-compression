"""Four-tier atomic-checkpointed runners for SC203-Cal Lab (Parity, Canary-8, Dev-27, Ablations & Robustness)."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import (
    CAL_PROTOCOL_VERSION,
    CANARY8_ITEMS,
    DEV27_ITEMS,
    MVTEC_TEXTURES5,
    MVTEC_UNALIGNED_TINY5,
    NON_CANARY19_ITEMS,
    PRIMARY_CONFIG,
    PROMOTION_GATE,
    TIER0_PARITY_ITEMS,
    VISA_HARD4,
)
from .calibrator import (
    CalibratorConfig,
    CompactINT8Router,
    fit_scale_calibrator,
)
from .codec_and_bank import (
    CodecConfig,
    PCASpectrum,
    build_calibrated_bank,
    build_pure_bplus_bank,
    fit_pca_spectrum,
    load_sc3c_bank,
    score_sc3c_bank,
    score_single_scale_tokens,
)
from .datasets import (
    DATASET_SOURCES,
    expected_mask_geometry,
    load_locked_manifest_split,
    make_nested_subsets,
    make_resplit_indices,
    split_cal_fit_and_threshold,
    validate_npz_mask_geometry,
)
from .features import ensure_category_feature_cache, load_dinov2_encoder
from .metrics import (
    ExtendedLocalization,
    evaluate_conformal_deployment_threshold,
    evaluate_predictions,
    paired_stratified_image_bootstrap,
    summarize_stratum_from_bootstrap,
)


def write_csv_atomic(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def primary_cal_config(**overrides) -> CalibratorConfig:
    kw = dict(
        cal_mode="A5_primary",
        quantile_mode=PRIMARY_CONFIG["quantile_mode"],
        q_hi=PRIMARY_CONFIG["q_hi"],
        shrinkage_mode=PRIMARY_CONFIG["shrinkage_mode"],
        shrinkage_m0=PRIMARY_CONFIG["shrinkage_m0"],
        shrinkage_c0=PRIMARY_CONFIG["shrinkage_c0"],
        floor_alpha=PRIMARY_CONFIG["floor_alpha"],
        blend_eta=PRIMARY_CONFIG["blend_eta"],
        min_support_images=PRIMARY_CONFIG["min_support_images"],
        eps=PRIMARY_CONFIG["eps"],
    )
    kw.update(overrides)
    return CalibratorConfig(**kw)


def _format_metric_row(
    *,
    dataset: str,
    category: str,
    variant: str,
    codec: str,
    budget_kib: str | int,
    bank_info: dict,
    loaded_info: dict,
    metrics: dict,
    extra: dict | None = None,
) -> dict:
    def _pct(val):
        return None if val is None else round(100.0 * float(val), 4)

    row = {
        "dataset": dataset,
        "category": category,
        "variant": variant,
        "codec": codec,
        "budget_kib": budget_kib,
        "raw_bytes": int(bank_info["raw_bytes"]),
        "raw_kib": round(bank_info["raw_bytes"] / 1024.0, 3),
        "cal_payload_bytes": int(bank_info.get("cal_payload_bytes", 0)),
        "pca_cols_s0": int(bank_info["pca_cols"][0]),
        "pca_cols_s1": int(bank_info["pca_cols"][1]) if len(bank_info["pca_cols"]) > 1 else 0,
        "load_ms": round(float(loaded_info["load_ms"]), 3),
        "pixel_ap_pct": _pct(metrics["pixel_ap"]),
        "pixel_f1_max_pct": _pct(metrics["pixel_f1_max"]),
        "pixel_auroc_pct": _pct(metrics["pixel_auroc"]),
        "aupro_05_pct": _pct(metrics["aupro_05"]),
        "aupro_30_pct": _pct(metrics["aupro_30"]),
        "small_q25_aupro_05_pct": _pct(metrics["small_q25_aupro_05"]),
        "small_frac_aupro_05_pct": _pct(metrics["small_frac_aupro_05"]),
        "image_auroc_pct": _pct(metrics["image_auroc"]),
        "image_ap_pct": _pct(metrics["image_ap"]),
        "fpr_at_95tpr_pct": _pct(metrics["fpr_at_95tpr"]),
        "regions": int(metrics["regions"]),
        "small_frac_regions": int(metrics["small_frac_regions"]),
        "n_test_images": int(metrics["n_test_images"]),
        "all_finite": int(metrics["all_finite"]),
    }
    if extra:
        row.update(extra)
    return row


def _prepare_category_assets(
    dataset: str,
    category: str,
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    encoder,
    device: torch.device,
    arch: str = "b14",
    batch_size: int = 8,
) -> tuple[dict, dict, ExtendedLocalization]:
    mpath = manifests_root / dataset / f"{category}.json"
    pp = DATASET_SOURCES[dataset]["preprocessing"] if dataset in DATASET_SOURCES else "full-frame"
    split = load_locked_manifest_split(mpath, dataset_roots[dataset], mask_size=(224, 224), preprocessing=pp)
    cache = ensure_category_feature_cache(
        split,
        encoder,
        device,
        cache_root,
        arch=arch,
        batch_size=batch_size,
    )
    vloc = split["valid_loc"]
    evaluator = ExtendedLocalization(split["masks"][vloc] if not vloc.all() else split["masks"]).on_device(device)
    return split, cache, evaluator


def _fit_spectra_and_routers(
    build_tokens: list[np.ndarray | torch.Tensor],
    device: torch.device,
    *,
    router_type: str = "coords64_int8",
    num_routes: int = 16,
    router_dim: int | None = None,
    coord_seed: int = 20301,
    router_seed: int = 0,
    spectra_override: list[PCASpectrum] | None = None,
) -> tuple[list[PCASpectrum], list[CompactINT8Router]]:
    spectra = (
        spectra_override
        if spectra_override is not None
        else [fit_pca_spectrum(t, device=device, ev_threshold=0.99) for t in build_tokens]
    )
    routers = [
        CompactINT8Router.fit(
            t,
            device,
            router_type=router_type,
            num_routes=num_routes,
            router_dim=router_dim,
            coord_seed=coord_seed,
            router_seed=router_seed,
        )
        for t in build_tokens
    ]
    return spectra, routers


def _profile_batch1_latency(
    test_tokens: list[np.ndarray | torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    n_warmup: int = 5,
    n_runs: int = 30,
) -> dict[str, float]:
    """Synchronized batch-1 timing separating cached-feature PCA scoring vs routing+calibration overhead."""
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    n_avail = int(test_tokens[0].shape[0])
    # Preload small subset on GPU to measure pure scoring compute (cached-feature timing)
    sample_toks = [
        torch.as_tensor(np.asarray(t[: min(n_avail, n_runs + n_warmup)]), device=device, dtype=torch.float32)
        for t in test_tokens
    ]
    n_s = int(sample_toks[0].shape[0])

    # Warmup
    for i in range(min(n_warmup, n_s)):
        single = [s[i : i + 1] for s in sample_toks]
        score_sc3c_bank(single, loaded_bank, device, batch_size=1)

    total_ms = []
    cal_only_ms = []
    heads = loaded_bank["heads"]
    cals = loaded_bank["calibrators"]
    cal_on = loaded_bank["cal_enabled"]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for r in range(n_runs):
        idx = r % n_s
        single = [s[idx : idx + 1] for s in sample_toks]

        _sync()
        t0 = perf_counter()
        score_sc3c_bank(single, loaded_bank, device, batch_size=1)
        _sync()
        total_ms.append((perf_counter() - t0) * 1000.0)

        if cal_on:
            # Time routing + affine apply alone
            raw_maps = [score_single_scale_tokens(tok, head, device, batch_size=1) for tok, head in zip(single, heads, strict=True)]
            _sync()
            tc0 = perf_counter()
            for s_idx, tok in enumerate(single):
                cobj = cals[s_idx]
                rids = cobj["router"].route_tokens_3d(tok, device, image_batch=1, prepared=cobj["prepared_router"])
                _ = raw_maps[s_idx] * cobj["slope_a"][rids] + cobj["intercept_b"][rids]
            _sync()
            cal_only_ms.append((perf_counter() - tc0) * 1000.0)
        else:
            cal_only_ms.append(0.0)

    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    )
    return {
        "cached_score_p50_ms": round(float(np.percentile(total_ms, 50)), 4),
        "cached_score_p95_ms": round(float(np.percentile(total_ms, 95)), 4),
        "cal_overhead_p50_ms": round(float(np.percentile(cal_only_ms, 50)), 4),
        "cal_overhead_p95_ms": round(float(np.percentile(cal_only_ms, 95)), 4),
        "bank_vram_kib": round(float(loaded_bank["vram_bytes"]) / 1024.0, 2),
        "peak_scoring_vram_mib": round(peak_vram_mib, 2),
    }


# =============================================================================
# TIER 0 — Parity, Identity & Hard Byte Budget Verification
# =============================================================================
def run_tier0_parity(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = TIER0_PARITY_ITEMS,
    encoder=None,
) -> dict:
    """Verify exact B+ parity, K=1 algebraic identity, eta=0 bit-exact identity, and <=256 KiB cap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("b14", device, max_block=8)

    rows = []
    checks = []
    try:
        for ds, cat in items:
            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="b14",
            )
            spectra = [fit_pca_spectrum(t, device=device, ev_threshold=0.99) for t in cache["build"]]

            # 1. Pure B+ Full & 256 KiB parity rows
            for cap_label, cap_b in (("full", None), ("256", 256 * 1024)):
                ccfg = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap_b)
                b_bank = build_pure_bplus_bank(spectra, ccfg)
                b_load = load_sc3c_bank(b_bank["payload"], device)
                s_b, m_b = score_sc3c_bank(cache["test"], b_load, device)
                met_b = evaluate_predictions(split["labels"], split["masks"], s_b, m_b, device, evaluator=ev)
                rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"bplus_int8_{cap_label}", codec="int8",
                    budget_kib=cap_label, bank_info=b_bank, loaded_info=b_load, metrics=met_b,
                ))

            # 2. K=1 algebraic identity (NO shortcut!) & eta=0 production bypass on SAME PCA payload
            ccfg_256 = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)
            _, rtrs_k1 = _fit_spectra_and_routers(
                cache["build"], device, router_type="coords64_int8", num_routes=1, spectra_override=spectra
            )
            cal_k1 = build_calibrated_bank(
                spectra, rtrs_k1, cache["calibration"], ccfg_256, primary_cal_config(cal_mode="A5_primary"), device
            )
            assert cal_k1["raw_bytes"] <= 256 * 1024
            ld_pca_only = load_sc3c_bank(cal_k1["pca_only_payload"], device)
            ld_k1 = load_sc3c_bank(cal_k1["payload"], device)
            _, m_raw = score_sc3c_bank(cache["test"], ld_pca_only, device)
            _, m_k1 = score_sc3c_bank(cache["test"], ld_k1, device)
            k1_max_diff = float((m_raw - m_k1).abs().max().item())

            _, rtrs_k16 = _fit_spectra_and_routers(
                cache["build"], device, router_type="coords64_int8", num_routes=16, spectra_override=spectra
            )
            cal_eta0 = build_calibrated_bank(
                spectra, rtrs_k16, cache["calibration"], ccfg_256, primary_cal_config(blend_eta=0.0), device
            )
            assert cal_eta0["raw_bytes"] <= 256 * 1024
            ld_pca_16 = load_sc3c_bank(cal_eta0["pca_only_payload"], device)
            ld_eta0 = load_sc3c_bank(cal_eta0["payload"], device)
            _, m_raw16 = score_sc3c_bank(cache["test"], ld_pca_16, device)
            _, m_eta0 = score_sc3c_bank(cache["test"], ld_eta0, device)
            eta0_max_diff = float((m_raw16 - m_eta0).abs().max().item())

            # 3. Primary A5 @ 256 KiB byte cap check
            cal_a5 = build_calibrated_bank(
                spectra, rtrs_k16, cache["calibration"], ccfg_256, primary_cal_config(), device
            )
            assert cal_a5["raw_bytes"] <= 256 * 1024
            ld_a5 = load_sc3c_bank(cal_a5["payload"], device)
            s_a5, m_a5, diag_a5 = score_sc3c_bank(cache["test"], ld_a5, device, return_diagnostics=True)
            met_a5 = evaluate_predictions(split["labels"], split["masks"], s_a5, m_a5, device, evaluator=ev)
            rows.append(_format_metric_row(
                dataset=ds, category=cat, variant="cal_A5_int8_256", codec="int8",
                budget_kib="256", bank_info=cal_a5, loaded_info=ld_a5, metrics=met_a5,
                extra={"test_fallback_frac": round(diag_a5["test_fallback_token_frac_mean"], 4)},
            ))

            chk = {
                "dataset": ds,
                "category": cat,
                "manifest_sha256": split["manifest_sha256"],
                "k1_algebraic_max_diff": k1_max_diff,
                "eta0_bypass_max_diff": eta0_max_diff,
                "a5_raw_bytes": cal_a5["raw_bytes"],
                "a5_under_256k": int(cal_a5["raw_bytes"] <= 256 * 1024),
                "pass": bool(k1_max_diff < 1e-4 and eta0_max_diff == 0.0 and cal_a5["raw_bytes"] <= 256 * 1024),
            }
            checks.append(chk)
            if not chk["pass"]:
                raise AssertionError(f"Tier 0 check failed for {ds}/{cat}: {chk}")
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv_atomic(out_dir / "tier0_parity.csv", rows)
    report = {"protocol": CAL_PROTOCOL_VERSION, "status": "PASS", "checks": checks, "rows": rows}
    write_json_atomic(out_dir / "tier0_parity_report.json", report)
    return report


# =============================================================================
# TIER 1 — Canary-8 (3-Way 256 KiB Displacement + Component Ladder A0->A5 + Shift-Only)
# =============================================================================
def run_tier1_canary8(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = CANARY8_ITEMS,
    encoder=None,
) -> dict[str, list[dict]]:
    """Run Canary-8: 3-way 256 KiB budget displacement, full-rank isolation, and unconfounded A0->A5 ladder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("b14", device, max_block=8)

    threeway_rows: list[dict] = []
    ladder_rows: list[dict] = []
    diag_rows: list[dict] = []

    ladder_specs = [
        ("A0_raw", primary_cal_config(cal_mode="A0_raw")),
        ("A1_unfloored_z", primary_cal_config(cal_mode="A1_unfloored_z")),
        ("A2_floored_z", primary_cal_config(cal_mode="A2_floored_z")),
        ("A3_reanchored_noshrink", primary_cal_config(cal_mode="A3_reanchored_noshrink")),
        ("A4_reanchored_shrink_eta1", primary_cal_config(cal_mode="A4_reanchored_shrink_eta1")),
        ("A5_primary", primary_cal_config(cal_mode="A5_primary")),
        ("control_shift_only", primary_cal_config(cal_mode="shift_only")),
    ]

    try:
        for ds, cat in items:
            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="b14",
            )
            spectra, routers = _fit_spectra_and_routers(
                cache["build"],
                device,
                router_type=PRIMARY_CONFIG["router_type"],
                num_routes=PRIMARY_CONFIG["num_routes"],
                router_dim=PRIMARY_CONFIG["router_dim"],
                coord_seed=PRIMARY_CONFIG["coord_seed"],
                router_seed=PRIMARY_CONFIG["router_seed"],
            )
            cal_routes = [rtr.route_tokens_3d(tc, device) for rtr, tc in zip(routers, cache["calibration"], strict=True)]
            test_routes = [rtr.route_tokens_3d(tt, device) for rtr, tt in zip(routers, cache["test"], strict=True)]

            # 1. Three-way 256 KiB budget displacement + Full-rank isolation
            for cap_label, cap_b in (("256", 256 * 1024), ("full", None)):
                ccfg = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap_b)
                b_bank = build_pure_bplus_bank(spectra, ccfg)
                b_load = load_sc3c_bank(b_bank["payload"], device)
                s_b, m_b = score_sc3c_bank(cache["test"], b_load, device)
                met_b = evaluate_predictions(split["labels"], split["masks"], s_b, m_b, device, evaluator=ev)
                threeway_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"1_bplus_full_allow_{cap_label}", codec="int8",
                    budget_kib=cap_label, bank_info=b_bank, loaded_info=b_load, metrics=met_b,
                ))

                cal_bank = build_calibrated_bank(
                    spectra, routers, cache["calibration"], ccfg, primary_cal_config(), device,
                    cal_routes_per_scale=cal_routes,
                )
                # (2) Raw scoring on Cal's exact reduced PCA payload
                pca_load = load_sc3c_bank(cal_bank["pca_only_payload"], device)
                raw_test_maps = [score_single_scale_tokens(tt, h, device) for tt, h in zip(cache["test"], pca_load["heads"], strict=True)]
                s_raw_red, m_raw_red = score_sc3c_bank(
                    cache["test"], pca_load, device, precomputed_raw_maps=raw_test_maps
                )
                met_raw_red = evaluate_predictions(split["labels"], split["masks"], s_raw_red, m_raw_red, device, evaluator=ev)
                pca_only_info = {
                    **cal_bank,
                    "raw_bytes": cal_bank["pca_only_raw_bytes"],
                    "cal_payload_bytes": 0,
                }
                threeway_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"2_raw_on_cal_pca_{cap_label}", codec="int8",
                    budget_kib=cap_label, bank_info=pca_only_info, loaded_info=pca_load, metrics=met_raw_red,
                ))

                # (3) Calibrated scoring on that exact same PCA payload
                cal_load = load_sc3c_bank(cal_bank["payload"], device)
                s_cal, m_cal, diag_cal = score_sc3c_bank(
                    cache["test"], cal_load, device,
                    precomputed_raw_maps=raw_test_maps, precomputed_routes=test_routes, return_diagnostics=True,
                )
                met_cal = evaluate_predictions(split["labels"], split["masks"], s_cal, m_cal, device, evaluator=ev)
                threeway_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"3_cal_A5_{cap_label}", codec="int8",
                    budget_kib=cap_label, bank_info=cal_bank, loaded_info=cal_load, metrics=met_cal,
                    extra={
                        "cal_fallback_frac": round(float(np.mean([p.cal_fallback_token_frac for p in cal_bank["cal_params"]])), 4),
                        "test_fallback_frac": round(diag_cal["test_fallback_token_frac_mean"], 4),
                    },
                ))

                # Component Ladder A0 -> A5 + Shift-Only on the SAME deployed 256 KiB PCA bank!
                if cap_label == "256":
                    for s_idx, prm in enumerate(cal_bank["cal_params"]):
                        diag_rows.append({"dataset": ds, "category": cat, "scale_idx": s_idx, **prm.diagnostics_dict()})

                    for v_name, v_cfg in ladder_specs:
                        v_bank = build_calibrated_bank(
                            spectra, routers, cache["calibration"], ccfg, v_cfg, device,
                            cal_routes_per_scale=cal_routes,
                        )
                        v_load = load_sc3c_bank(v_bank["payload"], device)
                        s_v, m_v, d_v = score_sc3c_bank(
                            cache["test"], v_load, device,
                            precomputed_raw_maps=raw_test_maps, precomputed_routes=test_routes, return_diagnostics=True,
                        )
                        met_v = evaluate_predictions(split["labels"], split["masks"], s_v, m_v, device, evaluator=ev)
                        ladder_rows.append(_format_metric_row(
                            dataset=ds, category=cat, variant=v_name, codec="int8",
                            budget_kib="256", bank_info=v_bank, loaded_info=v_load, metrics=met_v,
                            extra={
                                "degenerate_any": int(any(p.degenerate_pooled for p in v_bank["cal_params"])),
                                "floor_hit_routes_s0": int(v_bank["cal_params"][0].floor_hit.sum()),
                                "floor_hit_routes_s1": int(v_bank["cal_params"][1].floor_hit.sum()),
                                "cal_fallback_frac": round(float(np.mean([p.cal_fallback_token_frac for p in v_bank["cal_params"]])), 4),
                                "test_fallback_frac": round(d_v["test_fallback_token_frac_mean"], 4),
                            },
                        ))

            write_csv_atomic(out_dir / "tier1_canary8_threeway.csv", threeway_rows)
            write_csv_atomic(out_dir / "tier1_canary8_ladder.csv", ladder_rows)
            write_csv_atomic(out_dir / "tier1_canary8_route_diag.csv", diag_rows)
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {"threeway": threeway_rows, "ladder": ladder_rows, "diagnostics": diag_rows}


# =============================================================================
# TIER 2 — Full Dev-27 Decision Run (+ R4 Deployment Threshold + R6 Profiling + Promotion Gate)
# =============================================================================
def evaluate_promotion_gate(
    dev_rows: list[dict],
    boot_256: dict,
) -> dict:
    """Evaluate preregistered promotion gate on Dev-27 at primary adaptive-INT8 256 KiB."""
    eq = boot_256["equal_dataset_macro"]
    by_ds = boot_256["by_dataset"]

    strata_sets = {
        "visa_hard4": {f"visa/{c}" for c in VISA_HARD4},
        "visa_all12": {k for k in boot_256["item_keys"] if k.startswith("visa/")},
        "mvtec_textures5": {f"mvtec_ad/{c}" for c in MVTEC_TEXTURES5},
        "mvtec_unaligned_tiny5": {f"mvtec_ad/{c}" for c in MVTEC_UNALIGNED_TINY5},
        "mvtec_all15": {k for k in boot_256["item_keys"] if k.startswith("mvtec_ad/")},
        "canary8": {f"{d}/{c}" for d, c in CANARY8_ITEMS},
        "non_canary19": {f"{d}/{c}" for d, c in NON_CANARY19_ITEMS},
    }
    strata_summary = {
        name: summarize_stratum_from_bootstrap(boot_256, keys) for name, keys in strata_sets.items()
    }

    ap_eq = eq.get("pixel_ap")
    fpr_eq = eq.get("fpr_at_95tpr")
    c_ap_pass = bool(
        ap_eq is not None
        and ap_eq["delta_mean_pp"] >= PROMOTION_GATE["min_equal_dataset_pixel_ap_delta_pp"]
        and ap_eq["ci95_low_pp"] > PROMOTION_GATE["require_pixel_ap_ci95_low_gt"]
    )
    c_fpr_pass = bool(fpr_eq is not None and fpr_eq["delta_mean_pp"] < PROMOTION_GATE["require_fpr95_delta_lt"])

    ds_aupro_pass = True
    for ds_name, ds_d in by_ds.items():
        if ds_d.get("aupro_05") is not None and ds_d["aupro_05"]["delta_mean_pp"] < -PROMOTION_GATE["max_dataset_aupro_loss_pp"]:
            ds_aupro_pass = False

    guardrail_statuses = {}
    for gname, metric_k in (
        ("mvtec_textures5", "aupro_05"),
        ("mvtec_unaligned_tiny5", "aupro_05"),
        ("mvtec_all15", "small_frac_aupro_05"),
        ("visa_all12", "small_frac_aupro_05"),
    ):
        stat = strata_summary.get(gname, {}).get(metric_k)
        if stat is None:
            guardrail_statuses[f"{gname}__{metric_k}"] = "INCONCLUSIVE"
        elif stat["ci95_low_pp"] > PROMOTION_GATE["min_stratum_aupro_ci95_low_pp"]:
            guardrail_statuses[f"{gname}__{metric_k}"] = "PASS"
        elif stat["ci95_high_pp"] < PROMOTION_GATE["min_stratum_aupro_ci95_low_pp"]:
            guardrail_statuses[f"{gname}__{metric_k}"] = "FAIL"
        else:
            guardrail_statuses[f"{gname}__{metric_k}"] = "INCONCLUSIVE"

    cal_rows = [r for r in dev_rows if r["variant"] == "3_cal_A5_256"]
    max_bytes = max((int(r["raw_bytes"]) for r in cal_rows), default=0)
    sys_pass = bool(
        max_bytes <= PROMOTION_GATE["max_primary_raw_bytes"]
        and all(int(r["all_finite"]) == 1 for r in cal_rows)
    )

    all_guard_pass = all(v == "PASS" for v in guardrail_statuses.values())
    any_guard_fail = any(v == "FAIL" for v in guardrail_statuses.values())

    if c_ap_pass and c_fpr_pass and ds_aupro_pass and all_guard_pass and sys_pass:
        overall = "PROMOTE_TO_BLIND"
    elif any_guard_fail or (not sys_pass) or (not ds_aupro_pass):
        overall = "FAIL"
    else:
        overall = "HOLD_OR_INCONCLUSIVE"

    return {
        "protocol": CAL_PROTOCOL_VERSION,
        "overall_verdict": overall,
        "criteria": {
            "primary_pixel_ap_pass": c_ap_pass,
            "fpr95_improved_pass": c_fpr_pass,
            "dataset_aupro_loss_guard_pass": ds_aupro_pass,
            "systems_budget_and_finite_pass": sys_pass,
            "max_primary_raw_bytes": max_bytes,
            "stratum_guardrails": guardrail_statuses,
        },
        "equal_dataset_macro_bootstrap": eq,
        "by_dataset_bootstrap": by_ds,
        "strata_bootstrap": strata_summary,
    }


def run_tier2_dev27_decision(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = DEV27_ITEMS,
    n_bootstrap: int = 2000,
    save_maps_for_offline_boot: bool = True,
    encoder=None,
) -> dict:
    """Locked Full Dev-27 decision run: 3-way 256 KiB + full-rank + R4 conformal threshold + R6 profiling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "tier2_saved_maps"
    if save_maps_for_offline_boot:
        maps_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / "tier2_dev27_checkpoint.json"
    done_map: dict[str, dict] = {}
    if ckpt_path.exists():
        done_map = json.loads(ckpt_path.read_text(encoding="utf-8"))

    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("b14", device, max_block=8)

    try:
        for ds, cat in items:
            item_key = f"{ds}/{cat}"
            map_npz = maps_dir / f"{ds}__{cat}.npz"
            expected_pp = DATASET_SOURCES[ds]["preprocessing"] if ds in DATASET_SOURCES else "full-frame"
            cached_entry = done_map.get(item_key)
            cached_pp = cached_entry.get("mask_preprocessing", "full-frame") if cached_entry is not None else None
            if cached_entry is not None and cached_pp == expected_pp:
                if not save_maps_for_offline_boot:
                    continue
                if map_npz.exists():
                    npz_ok = True
                    try:
                        with np.load(map_npz, allow_pickle=False) as z_chk:
                            validate_npz_mask_geometry(z_chk, ds, map_npz)
                    except ValueError:
                        npz_ok = False
                    if npz_ok:
                        continue

            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="b14",
            )
            spectra, routers = _fit_spectra_and_routers(
                cache["build"],
                device,
                router_type=PRIMARY_CONFIG["router_type"],
                num_routes=PRIMARY_CONFIG["num_routes"],
                router_dim=PRIMARY_CONFIG["router_dim"],
                coord_seed=PRIMARY_CONFIG["coord_seed"],
                router_seed=PRIMARY_CONFIG["router_seed"],
            )
            cal_routes = [rtr.route_tokens_3d(tc, device) for rtr, tc in zip(routers, cache["calibration"], strict=True)]
            test_routes = [rtr.route_tokens_3d(tt, device) for rtr, tt in zip(routers, cache["test"], strict=True)]

            cat_rows = []
            saved_arrays: dict[str, np.ndarray] = {
                "labels": split["labels"],
                "masks": split["masks"],
                "valid_loc": split["valid_loc"].astype(bool),
                "mask_geometry": np.asarray(expected_mask_geometry(ds)),
            }
            prof_rows = []

            for cap_label, cap_b in (("256", 256 * 1024), ("full", None)):
                ccfg = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap_b)
                b_bank = build_pure_bplus_bank(spectra, ccfg)
                b_load = load_sc3c_bank(b_bank["payload"], device)
                s_b, m_b = score_sc3c_bank(cache["test"], b_load, device)
                met_b = evaluate_predictions(split["labels"], split["masks"], s_b, m_b, device, evaluator=ev)
                cat_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"1_bplus_full_allow_{cap_label}", codec="int8",
                    budget_kib=cap_label, bank_info=b_bank, loaded_info=b_load, metrics=met_b,
                ))

                cal_bank = build_calibrated_bank(
                    spectra, routers, cache["calibration"], ccfg, primary_cal_config(), device,
                    cal_routes_per_scale=cal_routes,
                )
                pca_load = load_sc3c_bank(cal_bank["pca_only_payload"], device)
                raw_test_maps = [score_single_scale_tokens(tt, h, device) for tt, h in zip(cache["test"], pca_load["heads"], strict=True)]
                s_rr, m_rr = score_sc3c_bank(cache["test"], pca_load, device, precomputed_raw_maps=raw_test_maps)
                met_rr = evaluate_predictions(split["labels"], split["masks"], s_rr, m_rr, device, evaluator=ev)
                cat_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"2_raw_on_cal_pca_{cap_label}", codec="int8",
                    budget_kib=cap_label,
                    bank_info={**cal_bank, "raw_bytes": cal_bank["pca_only_raw_bytes"], "cal_payload_bytes": 0},
                    loaded_info=pca_load, metrics=met_rr,
                ))

                cal_load = load_sc3c_bank(cal_bank["payload"], device)
                s_c, m_c, d_c = score_sc3c_bank(
                    cache["test"], cal_load, device,
                    precomputed_raw_maps=raw_test_maps, precomputed_routes=test_routes, return_diagnostics=True,
                )
                met_c = evaluate_predictions(split["labels"], split["masks"], s_c, m_c, device, evaluator=ev)
                cat_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"3_cal_A5_{cap_label}", codec="int8",
                    budget_kib=cap_label, bank_info=cal_bank, loaded_info=cal_load, metrics=met_c,
                    extra={
                        "cal_fallback_frac": round(float(np.mean([p.cal_fallback_token_frac for p in cal_bank["cal_params"]])), 4),
                        "test_fallback_frac": round(d_c["test_fallback_token_frac_mean"], 4),
                    },
                ))

                if cap_label == "256":
                    saved_arrays["scores_bplus_256"] = s_b.detach().cpu().numpy().astype(np.float32)
                    saved_arrays["maps_bplus_256"] = m_b.detach().cpu().numpy().astype(np.float16)
                    saved_arrays["scores_cal_256"] = s_c.detach().cpu().numpy().astype(np.float32)
                    saved_arrays["maps_cal_256"] = m_c.detach().cpu().numpy().astype(np.float16)

                    # R6 Systems Profiling on 256 KiB pair
                    prof_b = _profile_batch1_latency(cache["test"], b_load, device)
                    prof_c = _profile_batch1_latency(cache["test"], cal_load, device)
                    prof_rows.append({"dataset": ds, "category": cat, "variant": "bplus_256", "raw_bytes": b_bank["raw_bytes"], "load_ms": round(b_load["load_ms"], 3), **prof_b})
                    prof_rows.append({"dataset": ds, "category": cat, "variant": "cal_A5_256", "raw_bytes": cal_bank["raw_bytes"], "load_ms": round(cal_load["load_ms"], 3), **prof_c})

            # R4 Independent Deployment Threshold Canary (60% cal_fit / 40% cal_threshold inside locked calibration)
            n_cal = int(cache["calibration"][0].shape[0])
            fit_idx, thr_idx = split_cal_fit_and_threshold(n_cal, fit_fraction=0.60, seed=100)
            r4_rows = []
            ccfg_256 = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)
            b_bank_r4 = build_pure_bplus_bank(spectra, ccfg_256)
            b_load_r4 = load_sc3c_bank(b_bank_r4["payload"], device)
            cal_fit_toks = [np.asarray(t[fit_idx]) for t in cache["calibration"]]
            cal_thr_toks = [np.asarray(t[thr_idx]) for t in cache["calibration"]]

            cal_bank_r4 = build_calibrated_bank(
                spectra, routers, cal_fit_toks, ccfg_256, primary_cal_config(), device
            )
            cal_load_r4 = load_sc3c_bank(cal_bank_r4["payload"], device)

            if len(thr_idx) > 0:
                s_thr_b, _ = score_sc3c_bank(cal_thr_toks, b_load_r4, device)
                s_tst_b, _ = score_sc3c_bank(cache["test"], b_load_r4, device)
                s_thr_c, _ = score_sc3c_bank(cal_thr_toks, cal_load_r4, device)
                s_tst_c, _ = score_sc3c_bank(cache["test"], cal_load_r4, device)
                thr_b_np, tst_b_np = s_thr_b.cpu().numpy(), s_tst_b.cpu().numpy()
                thr_c_np, tst_c_np = s_thr_c.cpu().numpy(), s_tst_c.cpu().numpy()
            else:
                thr_b_np = thr_c_np = np.empty(0, dtype=np.float64)
                tst_b_np = tst_c_np = np.zeros(len(split["labels"]), dtype=np.float64)

            for nom_far in (0.05, 0.10):
                res_b = evaluate_conformal_deployment_threshold(thr_b_np, split["labels"], tst_b_np, nominal_far=nom_far)
                res_c = evaluate_conformal_deployment_threshold(thr_c_np, split["labels"], tst_c_np, nominal_far=nom_far)
                r4_rows.append({"dataset": ds, "category": cat, "variant": "bplus_256", "n_cal_fit": len(fit_idx), **res_b})
                r4_rows.append({"dataset": ds, "category": cat, "variant": "cal_A5_256", "n_cal_fit": len(fit_idx), **res_c})

            if save_maps_for_offline_boot:
                np.savez_compressed(map_npz, **saved_arrays)

            done_map[item_key] = {
                "mask_preprocessing": split["preprocessing"],
                "mask_crop_audit": split["mask_crop_audit"],
                "rows": cat_rows,
                "r4_rows": r4_rows,
                "prof_rows": prof_rows,
            }
            write_json_atomic(ckpt_path, done_map)
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    all_rows = [r for k in (f"{d}/{c}" for d, c in items) if k in done_map for r in done_map[k]["rows"]]
    all_r4 = [r for k in (f"{d}/{c}" for d, c in items) if k in done_map for r in done_map[k]["r4_rows"]]
    all_prof = [r for k in (f"{d}/{c}" for d, c in items) if k in done_map for r in done_map[k]["prof_rows"]]
    write_csv_atomic(out_dir / "tier2_dev27_metrics.csv", all_rows)
    write_csv_atomic(out_dir / "tier2_r4_conformal_thresholds.csv", all_r4)
    write_csv_atomic(out_dir / "tier2_r6_systems_profile.csv", all_prof)

    # Paired bootstrap & Promotion Gate verdict from saved maps
    verdict = None
    if save_maps_for_offline_boot and n_bootstrap > 0:
        boot_items = []
        for ds, cat in items:
            npz_p = maps_dir / f"{ds}__{cat}.npz"
            if npz_p.exists():
                with np.load(npz_p, allow_pickle=False) as z:
                    validate_npz_mask_geometry(z, ds, npz_p)
                    boot_items.append({
                        "dataset": ds,
                        "category": cat,
                        "labels": z["labels"],
                        "masks": z["masks"],
                        "scores_a": z["scores_cal_256"],
                        "scores_b": z["scores_bplus_256"],
                        "maps_a": z["maps_cal_256"].astype(np.float32),
                        "maps_b": z["maps_bplus_256"].astype(np.float32),
                    })
        if boot_items:
            boot_res = paired_stratified_image_bootstrap(boot_items, n_resamples=n_bootstrap, seed=0)
            verdict = evaluate_promotion_gate(all_rows, boot_res)
            write_json_atomic(out_dir / "tier2_promotion_verdict.json", verdict)
    elif (out_dir / "tier2_promotion_verdict.json").exists():
        print(
            "[WARNING] save_maps_for_offline_boot=False (or n_bootstrap=0); existing tier2_promotion_verdict.json "
            "was NOT refreshed and may be stale relative to newly written CSVs.",
            flush=True,
        )

    return {"rows": all_rows, "r4_rows": all_r4, "prof_rows": all_prof, "verdict": verdict}


# =============================================================================
# TIER 3A — Block A2 Hyperparameter & Representation Sweeps (Canary-8)
# =============================================================================
def run_tier3_a2_sweeps(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = CANARY8_ITEMS,
    encoder=None,
) -> list[dict]:
    """1D sensitivity sweeps around locked A5 on Canary-8 (K, eta, alpha, q_hi, router, quantile, shrinkage)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("b14", device, max_block=8)

    rows: list[dict] = []
    ccfg_256 = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)

    try:
        for ds, cat in items:
            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="b14",
            )
            spectra = [fit_pca_spectrum(t, device=device, ev_threshold=0.99) for t in cache["build"]]

            # Cache routers by (router_type, K)
            router_cache: dict[tuple[str, int], tuple[list[CompactINT8Router], list[torch.Tensor], list[torch.Tensor]]] = {}

            def _get_router(rtype: str, k_val: int):
                key = (rtype, int(k_val))
                if key not in router_cache:
                    _, rtrs = _fit_spectra_and_routers(
                        cache["build"], device, router_type=rtype, num_routes=k_val,
                        coord_seed=PRIMARY_CONFIG["coord_seed"], router_seed=PRIMARY_CONFIG["router_seed"],
                        spectra_override=spectra,
                    )
                    cr = [r.route_tokens_3d(tc, device) for r, tc in zip(rtrs, cache["calibration"], strict=True)]
                    tr = [r.route_tokens_3d(tt, device) for r, tt in zip(rtrs, cache["test"], strict=True)]
                    router_cache[key] = (rtrs, cr, tr)
                return router_cache[key]

            sweep_specs: list[tuple[str, str, str, int, CalibratorConfig]] = []
            # 1. K sweep
            for k_v in (4, 8, 16, 32):
                sweep_specs.append(("sweep_K", f"K={k_v}", "coords64_int8", k_v, primary_cal_config()))
            # 2. eta sweep
            for eta_v in (0.0, 0.25, 0.50, 0.75, 1.0):
                sweep_specs.append(("sweep_eta", f"eta={eta_v:.2f}", "coords64_int8", 16, primary_cal_config(blend_eta=eta_v)))
            # 3. alpha sweep
            for a_v in (0.0, 0.25, 0.50, 0.75, 1.0):
                sweep_specs.append(("sweep_alpha", f"alpha={a_v:.2f}", "coords64_int8", 16, primary_cal_config(floor_alpha=a_v)))
            # 4. q_hi sweep
            for q_v in (0.90, 0.95, 0.99):
                sweep_specs.append(("sweep_qhi", f"qhi={q_v:.2f}", "coords64_int8", 16, primary_cal_config(q_hi=q_v)))
            # 5. router representation sweep
            for rtype in ("coords64_int8", "full768_int8", "dct32_int8"):
                sweep_specs.append(("sweep_router", rtype, rtype, 16, primary_cal_config()))
            # 6. quantile estimator & shrinkage mode controls
            sweep_specs.append(("sweep_estimator", "token_pooled_quantiles", "coords64_int8", 16, primary_cal_config(quantile_mode="token_pooled")))
            sweep_specs.append(("sweep_estimator", "joint_image_token_shrink", "coords64_int8", 16, primary_cal_config(shrinkage_mode="joint_image_token")))

            for group, label, rtype, k_v, c_cfg in sweep_specs:
                rtrs, cr, tr = _get_router(rtype, k_v)
                bank = build_calibrated_bank(
                    spectra, rtrs, cache["calibration"], ccfg_256, c_cfg, device, cal_routes_per_scale=cr
                )
                ld = load_sc3c_bank(bank["payload"], device)
                s_v, m_v, d_v = score_sc3c_bank(cache["test"], ld, device, precomputed_routes=tr, return_diagnostics=True)
                met = evaluate_predictions(split["labels"], split["masks"], s_v, m_v, device, evaluator=ev)
                rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"{group}:{label}", codec="int8",
                    budget_kib="256", bank_info=bank, loaded_info=ld, metrics=met,
                    extra={
                        "sweep_group": group,
                        "sweep_label": label,
                        "router_type": rtype,
                        "num_routes": k_v,
                        "test_fallback_frac": round(d_v["test_fallback_token_frac_mean"], 4),
                    },
                ))
            write_csv_atomic(out_dir / "tier3_a2_sweeps.csv", rows)
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return rows


# =============================================================================
# TIER 3B — Block A3 Codec & Hard Budget Parity (INT8 & 2D-DCT-INT4 x full/256/128/64 KiB)
# =============================================================================
def run_tier3_a3_codec_budget(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = CANARY8_ITEMS,
    codecs: tuple[str, ...] = ("int8", "int4_dct"),
    budgets_kib: tuple[int | None, ...] = (None, 256, 128, 64),
    encoder=None,
) -> list[dict]:
    """Compare B+ vs locked A5 across codecs and hard raw byte budgets (with calibration stats refit per bank)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("b14", device, max_block=8)

    rows: list[dict] = []
    try:
        for ds, cat in items:
            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="b14",
            )
            spectra, routers = _fit_spectra_and_routers(
                cache["build"], device,
                router_type=PRIMARY_CONFIG["router_type"],
                num_routes=PRIMARY_CONFIG["num_routes"],
                coord_seed=PRIMARY_CONFIG["coord_seed"],
                router_seed=PRIMARY_CONFIG["router_seed"],
            )
            cal_routes = [r.route_tokens_3d(tc, device) for r, tc in zip(routers, cache["calibration"], strict=True)]
            test_routes = [r.route_tokens_3d(tt, device) for r, tt in zip(routers, cache["test"], strict=True)]

            for codec in codecs:
                for b_kib in budgets_kib:
                    cap_b = None if b_kib is None else int(b_kib) * 1024
                    cap_lbl = "full" if b_kib is None else str(b_kib)
                    ccfg = CodecConfig(side_mode="adaptive", codec=codec, budget_bytes=cap_b)

                    b_bank = build_pure_bplus_bank(spectra, ccfg)
                    b_load = load_sc3c_bank(b_bank["payload"], device)
                    s_b, m_b = score_sc3c_bank(cache["test"], b_load, device)
                    met_b = evaluate_predictions(split["labels"], split["masks"], s_b, m_b, device, evaluator=ev)
                    rows.append(_format_metric_row(
                        dataset=ds, category=cat, variant=f"bplus_{codec}_{cap_lbl}", codec=codec,
                        budget_kib=cap_lbl, bank_info=b_bank, loaded_info=b_load, metrics=met_b,
                    ))

                    c_bank = build_calibrated_bank(
                        spectra, routers, cache["calibration"], ccfg, primary_cal_config(), device,
                        cal_routes_per_scale=cal_routes,
                    )
                    c_load = load_sc3c_bank(c_bank["payload"], device)
                    s_c, m_c, d_c = score_sc3c_bank(cache["test"], c_load, device, precomputed_routes=test_routes, return_diagnostics=True)
                    met_c = evaluate_predictions(split["labels"], split["masks"], s_c, m_c, device, evaluator=ev)
                    rows.append(_format_metric_row(
                        dataset=ds, category=cat, variant=f"cal_A5_{codec}_{cap_lbl}", codec=codec,
                        budget_kib=cap_lbl, bank_info=c_bank, loaded_info=c_load, metrics=met_c,
                        extra={"test_fallback_frac": round(d_c["test_fallback_token_frac_mean"], 4)},
                    ))
            write_csv_atomic(out_dir / "tier3_a3_codec_budget.csv", rows)
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return rows


# =============================================================================
# TIER 3C — Robustness R1 (Seeds) & R2 (Low-Data Calibration/Build Scarcity)
# =============================================================================
def run_tier3_r1_r2_robustness(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = CANARY8_ITEMS,
    kmeans_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    coord_seeds: tuple[int, ...] = (20301, 20302, 20303),
    resplit_seeds: tuple[int, ...] = (11, 22, 33),
    ncal_sizes: tuple[int, ...] = (4, 8, 16, 32),
    nbuild_sizes: tuple[int, ...] = (16, 64),
    scarcity_seeds: tuple[int, ...] = (0, 1, 2),
    encoder=None,
) -> dict[str, list[dict]]:
    """Run R1 (separate K-Means, coord, and 80/20 resplit seeds) & R2 (N_cal & N_build scarcity with no-shrink control)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("b14", device, max_block=8)

    r1_rows: list[dict] = []
    r2_rows: list[dict] = []
    ccfg_256 = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)

    try:
        for ds, cat in items:
            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="b14",
            )
            spectra = [fit_pca_spectrum(t, device=device, ev_threshold=0.99) for t in cache["build"]]

            # --- R1a: K-Means initialization seeds (fixed coords & manifest) ---
            for ks in kmeans_seeds:
                _, rtrs = _fit_spectra_and_routers(
                    cache["build"], device, router_type="coords64_int8", num_routes=16,
                    coord_seed=PRIMARY_CONFIG["coord_seed"], router_seed=ks, spectra_override=spectra,
                )
                cb = build_calibrated_bank(spectra, rtrs, cache["calibration"], ccfg_256, primary_cal_config(), device)
                cl = load_sc3c_bank(cb["payload"], device)
                s_c, m_c = score_sc3c_bank(cache["test"], cl, device)
                met = evaluate_predictions(split["labels"], split["masks"], s_c, m_c, device, evaluator=ev)
                r1_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant="R1a_kmeans_seed", codec="int8", budget_kib="256",
                    bank_info=cb, loaded_info=cl, metrics=met, extra={"seed_type": "kmeans", "seed": ks},
                ))

            # --- R1b: Coordinate subset seeds (fixed K-Means seed & manifest) ---
            for cs in coord_seeds:
                _, rtrs = _fit_spectra_and_routers(
                    cache["build"], device, router_type="coords64_int8", num_routes=16,
                    coord_seed=cs, router_seed=PRIMARY_CONFIG["router_seed"], spectra_override=spectra,
                )
                cb = build_calibrated_bank(spectra, rtrs, cache["calibration"], ccfg_256, primary_cal_config(), device)
                cl = load_sc3c_bank(cb["payload"], device)
                s_c, m_c = score_sc3c_bank(cache["test"], cl, device)
                met = evaluate_predictions(split["labels"], split["masks"], s_c, m_c, device, evaluator=ev)
                r1_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant="R1b_coord_seed", codec="int8", budget_kib="256",
                    bank_info=cb, loaded_info=cl, metrics=met, extra={"seed_type": "coord", "seed": cs},
                ))

            # --- R1c: Secondary 80/20 normal re-split with newly fitted paired B+ ---
            n_b = int(cache["build"][0].shape[0])
            n_c = int(cache["calibration"][0].shape[0])
            comb = [np.concatenate([np.asarray(b), np.asarray(c)], axis=0) for b, c in zip(cache["build"], cache["calibration"], strict=True)]
            for ss in resplit_seeds:
                b_idx, c_idx = make_resplit_indices(n_b, n_c, split_seed=ss)
                b_sub = [x[b_idx] for x in comb]
                c_sub = [x[c_idx] for x in comb]
                sp_s, rt_s = _fit_spectra_and_routers(
                    b_sub, device, router_type="coords64_int8", num_routes=16,
                    coord_seed=PRIMARY_CONFIG["coord_seed"], router_seed=PRIMARY_CONFIG["router_seed"],
                )
                bb_s = build_pure_bplus_bank(sp_s, ccfg_256)
                bl_s = load_sc3c_bank(bb_s["payload"], device)
                sb, mb = score_sc3c_bank(cache["test"], bl_s, device)
                met_b = evaluate_predictions(split["labels"], split["masks"], sb, mb, device, evaluator=ev)
                r1_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant="R1c_resplit_bplus", codec="int8", budget_kib="256",
                    bank_info=bb_s, loaded_info=bl_s, metrics=met_b, extra={"seed_type": "resplit", "seed": ss},
                ))

                cb_s = build_calibrated_bank(sp_s, rt_s, c_sub, ccfg_256, primary_cal_config(), device)
                cl_s = load_sc3c_bank(cb_s["payload"], device)
                sc, mc = score_sc3c_bank(cache["test"], cl_s, device)
                met_c = evaluate_predictions(split["labels"], split["masks"], sc, mc, device, evaluator=ev)
                r1_rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant="R1c_resplit_cal_A5", codec="int8", budget_kib="256",
                    bank_info=cb_s, loaded_info=cl_s, metrics=met_c, extra={"seed_type": "resplit", "seed": ss},
                ))

            # --- R2a: Calibration scarcity (nested N_cal, fixed build, with vs without shrinkage + fallback log) ---
            _, rtrs_base = _fit_spectra_and_routers(
                cache["build"], device, router_type="coords64_int8", num_routes=16,
                coord_seed=PRIMARY_CONFIG["coord_seed"], router_seed=PRIMARY_CONFIG["router_seed"], spectra_override=spectra,
            )
            test_routes_base = [r.route_tokens_3d(tt, device) for r, tt in zip(rtrs_base, cache["test"], strict=True)]
            for s_seed in scarcity_seeds:
                sub_map = make_nested_subsets(n_c, (*ncal_sizes, n_c), seed=s_seed)
                for n_sz, idx_arr in sub_map.items():
                    c_sub = [np.asarray(t[idx_arr]) for t in cache["calibration"]]
                    for shrink_tag, c_cfg in (
                        ("cal_A5_shrink", primary_cal_config(cal_mode="A5_primary")),
                        ("cal_noshrink_ctrl", primary_cal_config(cal_mode="A5_primary", shrinkage_m0=0.0)),
                    ):
                        cb = build_calibrated_bank(spectra, rtrs_base, c_sub, ccfg_256, c_cfg, device)
                        cl = load_sc3c_bank(cb["payload"], device)
                        sc, mc, dc = score_sc3c_bank(cache["test"], cl, device, precomputed_routes=test_routes_base, return_diagnostics=True)
                        met = evaluate_predictions(split["labels"], split["masks"], sc, mc, device, evaluator=ev)
                        r2_rows.append(_format_metric_row(
                            dataset=ds, category=cat, variant=f"R2a_{shrink_tag}", codec="int8", budget_kib="256",
                            bank_info=cb, loaded_info=cl, metrics=met,
                            extra={
                                "scarcity_arm": "N_cal",
                                "n_build_used": n_b,
                                "n_cal_used": int(n_sz),
                                "seed": s_seed,
                                "supported_routes_mean": round(float(np.mean([int(p.supported.sum()) for p in cb["cal_params"]])), 2),
                                "cal_fallback_frac": round(float(np.mean([p.cal_fallback_token_frac for p in cb["cal_params"]])), 4),
                                "test_fallback_frac": round(dc["test_fallback_token_frac_mean"], 4),
                            },
                        ))

            # --- R2b: Build scarcity (nested N_build with paired refitted B+ and Cal) ---
            for s_seed in scarcity_seeds:
                b_map = make_nested_subsets(n_b, nbuild_sizes, seed=s_seed)
                for nb_sz, b_idx in b_map.items():
                    b_sub = [np.asarray(t[b_idx]) for t in cache["build"]]
                    sp_sub, rt_sub = _fit_spectra_and_routers(
                        b_sub, device, router_type="coords64_int8", num_routes=16,
                        coord_seed=PRIMARY_CONFIG["coord_seed"], router_seed=PRIMARY_CONFIG["router_seed"],
                    )
                    bb = build_pure_bplus_bank(sp_sub, ccfg_256)
                    bl = load_sc3c_bank(bb["payload"], device)
                    sb, mb = score_sc3c_bank(cache["test"], bl, device)
                    met_b = evaluate_predictions(split["labels"], split["masks"], sb, mb, device, evaluator=ev)
                    r2_rows.append(_format_metric_row(
                        dataset=ds, category=cat, variant="R2b_bplus", codec="int8", budget_kib="256",
                        bank_info=bb, loaded_info=bl, metrics=met_b,
                        extra={"scarcity_arm": "N_build", "n_build_used": int(nb_sz), "n_cal_used": n_c, "seed": s_seed},
                    ))

                    cb = build_calibrated_bank(sp_sub, rt_sub, cache["calibration"], ccfg_256, primary_cal_config(), device)
                    cl = load_sc3c_bank(cb["payload"], device)
                    sc, mc, dc = score_sc3c_bank(cache["test"], cl, device, return_diagnostics=True)
                    met_c = evaluate_predictions(split["labels"], split["masks"], sc, mc, device, evaluator=ev)
                    r2_rows.append(_format_metric_row(
                        dataset=ds, category=cat, variant="R2b_cal_A5", codec="int8", budget_kib="256",
                        bank_info=cb, loaded_info=cl, metrics=met_c,
                        extra={
                            "scarcity_arm": "N_build",
                            "n_build_used": int(nb_sz),
                            "n_cal_used": n_c,
                            "seed": s_seed,
                            "test_fallback_frac": round(dc["test_fallback_token_frac_mean"], 4),
                        },
                    ))

            write_csv_atomic(out_dir / "tier3_r1_seeds.csv", r1_rows)
            write_csv_atomic(out_dir / "tier3_r2_scarcity.csv", r2_rows)
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {"r1_seeds": r1_rows, "r2_scarcity": r2_rows}


# =============================================================================
# TIER 3D — Robustness R3 (Secondary Backbone DINOv2-S/14-reg4, D=384)
# =============================================================================
def run_tier3_r3_s14_backbone(
    *,
    dataset_roots: dict[str, Path],
    manifests_root: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    items: tuple[tuple[str, str], ...] = CANARY8_ITEMS,
    budgets_kib: tuple[int | None, ...] = (None, 64),
    encoder=None,
) -> list[dict]:
    """Transfer frozen A5 recipe to DINOv2-S/14-reg4 (D=384) at full-rank and matched 64 KiB cap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if own_enc:
        encoder = load_dinov2_encoder("s14", device, max_block=8)

    rows: list[dict] = []
    try:
        for ds, cat in items:
            split, cache, ev = _prepare_category_assets(
                ds, cat, dataset_roots=dataset_roots, manifests_root=manifests_root,
                cache_root=cache_root, encoder=encoder, device=device, arch="s14",
            )
            spectra, routers = _fit_spectra_and_routers(
                cache["build"], device,
                router_type=PRIMARY_CONFIG["router_type"],
                num_routes=PRIMARY_CONFIG["num_routes"],
                router_dim=PRIMARY_CONFIG["router_dim"],
                coord_seed=PRIMARY_CONFIG["coord_seed"],
                router_seed=PRIMARY_CONFIG["router_seed"],
            )
            cal_routes = [r.route_tokens_3d(tc, device) for r, tc in zip(routers, cache["calibration"], strict=True)]
            test_routes = [r.route_tokens_3d(tt, device) for r, tt in zip(routers, cache["test"], strict=True)]

            for b_kib in budgets_kib:
                cap_b = None if b_kib is None else int(b_kib) * 1024
                cap_lbl = "full" if b_kib is None else str(b_kib)
                ccfg = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=cap_b)

                bb = build_pure_bplus_bank(spectra, ccfg)
                bl = load_sc3c_bank(bb["payload"], device)
                sb, mb = score_sc3c_bank(cache["test"], bl, device)
                met_b = evaluate_predictions(split["labels"], split["masks"], sb, mb, device, evaluator=ev)
                rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"s14_bplus_{cap_lbl}", codec="int8",
                    budget_kib=cap_lbl, bank_info=bb, loaded_info=bl, metrics=met_b, extra={"arch": "s14"},
                ))

                cb = build_calibrated_bank(
                    spectra, routers, cache["calibration"], ccfg, primary_cal_config(), device, cal_routes_per_scale=cal_routes
                )
                cl = load_sc3c_bank(cb["payload"], device)
                sc, mc, dc = score_sc3c_bank(cache["test"], cl, device, precomputed_routes=test_routes, return_diagnostics=True)
                met_c = evaluate_predictions(split["labels"], split["masks"], sc, mc, device, evaluator=ev)
                rows.append(_format_metric_row(
                    dataset=ds, category=cat, variant=f"s14_cal_A5_{cap_lbl}", codec="int8",
                    budget_kib=cap_lbl, bank_info=cb, loaded_info=cl, metrics=met_c,
                    extra={"arch": "s14", "test_fallback_frac": round(dc["test_fallback_token_frac_mean"], 4)},
                ))
            write_csv_atomic(out_dir / "tier3_r3_s14_backbone.csv", rows)
    finally:
        if own_enc:
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return rows


# =============================================================================
# TIER 3E — Offline 10,000-Resample Paired Whole-Image Bootstrap (R5)
# =============================================================================
def run_tier3_r5_offline_bootstrap(
    *,
    out_dir: Path,
    items: tuple[tuple[str, str], ...] = DEV27_ITEMS,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    """Run exact 10,000-resample paired stratified whole-image bootstrap from saved Tier 2 maps."""
    maps_dir = out_dir / "tier2_saved_maps"
    ckpt_path = out_dir / "tier2_dev27_checkpoint.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Run Tier 2 first: missing {ckpt_path}")
    done_map = json.loads(ckpt_path.read_text(encoding="utf-8"))
    all_rows = []
    boot_items = []
    for ds, cat in items:
        item_key = f"{ds}/{cat}"
        expected_pp = DATASET_SOURCES[ds]["preprocessing"] if ds in DATASET_SOURCES else "full-frame"
        entry = done_map.get(item_key)
        if entry is None:
            raise ValueError(f"Missing Tier 2 checkpoint entry for {item_key} in {ckpt_path}")
        actual_pp = entry.get("mask_preprocessing", "full-frame")
        if actual_pp != expected_pp:
            raise ValueError(
                f"Stale Tier 2 checkpoint entry for {item_key}: mask_preprocessing={actual_pp!r}, "
                f"expected {expected_pp!r}. Re-run Tier 2 for {ds} first."
            )
        all_rows.extend(entry["rows"])

        npz_p = maps_dir / f"{ds}__{cat}.npz"
        if not npz_p.exists():
            raise FileNotFoundError(f"Missing saved Tier 2 maps: {npz_p}")
        with np.load(npz_p, allow_pickle=False) as z:
            validate_npz_mask_geometry(z, ds, npz_p)
            boot_items.append({
                "dataset": ds,
                "category": cat,
                "labels": z["labels"],
                "masks": z["masks"],
                "scores_a": z["scores_cal_256"],
                "scores_b": z["scores_bplus_256"],
                "maps_a": z["maps_cal_256"].astype(np.float32),
                "maps_b": z["maps_bplus_256"].astype(np.float32),
            })

    boot_res = paired_stratified_image_bootstrap(boot_items, n_resamples=n_resamples, seed=seed)
    verdict = evaluate_promotion_gate(all_rows, boot_res)
    verdict["n_resamples"] = int(n_resamples)
    verdict["per_category_bootstrap"] = boot_res["per_category"]
    write_json_atomic(out_dir / f"tier3_r5_bootstrap_{n_resamples}.json", verdict)
    return verdict
