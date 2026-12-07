"""Unified GPU Runner for Direction 1 (B+/v3 locked-core) and Direction 2 (v4 ceiling-breaking).

Runs on MVTec AD (15 classes) + VisA (12 classes) using the exact locked manifests
and center-crop/full-frame preprocessing from sc203_bplus.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from sc203_bplus.features import extract_single_pass_features
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)

from exp_codecs_and_v4 import (
    apply_spatial_norm_and_contrast,
    compute_build_spectral_leakage,
    compute_layout_descriptor,
    encode_dir1_arm,
    encode_v4_bank,
    fit_compact_global_layout_head,
    apply_v4_blend_and_score,
    load_offline_dinov2_b14,
    score_compact_global_layout_head,
    score_v4_raw_maps,
)

ROOT = Path(__file__).resolve().parent
MVTEC_RAW = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\cg-mix-experiment\data\mvtec_ad")
VISA_RAW = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\sota-competitors-benchmark\data\visa")
ENCODER_PATH = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\patchcore-hybrid-agreement\models\encoders-subspace\dinov2-base-reg4-block10-fp16.safetensors")
REF_STAGE1_H12 = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\newwest result\03_results\stage1_dev_h1_h2_h4\stage1_h1_h2.csv")
REF_STAGE1_H4 = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\newwest result\03_results\stage1_dev_h1_h2_h4\stage1_h4_codecs.csv")

PILOT6 = [
    ("mvtec_ad", "bottle"),
    ("mvtec_ad", "screw"),
    ("mvtec_ad", "carpet"),
    ("visa", "candle"),
    ("visa", "pcb4"),
    ("visa", "chewinggum"),
]

DEV27 = [("mvtec_ad", c) for c in DATASET_SOURCES["mvtec_ad"]["categories"]] + [
    ("visa", c) for c in DATASET_SOURCES["visa"]["categories"]
]

# Direction 1 configs: (tag, arm_name, budget_kib)
DIR1_SPECS = [
    ("B0_int8_full", "B0", None),
    ("B0_int8_256k", "B0", 256),
    ("B0_int8_128k", "B0", 128),
    ("B0_int8_64k", "B0", 64),
    ("B1_noqr_full", "B1", None),
    ("B1_noqr_256k", "B1", 256),
    ("B1_noqr_64k", "B1", 64),
    ("C0_dct2d_full", "C0", None),
    ("C0_dct2d_128k", "C0", 128),
    ("C0_dct2d_64k", "C0", 64),
    ("C1_dctL_full", "C1", None),
    ("C1_dctL_128k", "C1", 128),
    ("C1_dctL_64k", "C1", 64),
    ("S1_mseclip_full", "S1", None),
    ("S1_mseclip_128k", "S1", 128),
    ("S1_mseclip_64k", "S1", 64),
    ("S2_gptq_full", "S2", None),
    ("S2_gptq_128k", "S2", 128),
    ("S2_gptq_64k", "S2", 64),
    ("S2W_4060_128k", "S2_W4060", 128),
    ("S2W_4060_64k", "S2_W4060", 64),
]


def write_csv(path: Path, rows: list[dict]) -> None:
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


def _eval_record(
    dataset: str,
    category: str,
    direction: str,
    tag: str,
    budget_kib: int,
    enc: dict,
    loaded: dict,
    metrics: dict,
    encode_ms: float,
    leak_392: tuple[float, float] = (0.0, 0.0),
    leak_784: tuple[float, float] = (0.0, 0.0),
) -> dict:
    diags = loaded["diagnostics"]
    sin_vals = [d["sin_theta_max"] for d in diags if d["sin_theta_max"] is not None]
    return {
        "dataset": dataset,
        "category": category,
        "direction": direction,
        "tag": tag,
        "budget_kib": budget_kib,
        "feasible": int(enc["feasible"]),
        "raw_bytes": enc["raw_bytes"],
        "raw_kib": enc["raw_bytes"] / 1024.0,
        "cols_392": enc["cols_per_scale"][0],
        "cols_784": enc["cols_per_scale"][1],
        "full_392": enc["full_ranks"][0],
        "full_784": enc["full_ranks"][1],
        "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
        "orthonorm_err_max": max(d["orthonorm_fro_err"] for d in diags),
        "sin_theta_max": max(sin_vals) if sin_vals else None,
        "encode_ms": encode_ms,
        "load_ms": loaded["load_ms"],
        "leak_tot_392": leak_392[0],
        "leak_top_392": leak_392[1],
        "leak_tot_784": leak_784[0],
        "leak_top_784": leak_784[1],
        "aupro_05_pct": 100.0 * metrics["aupro_05"],
        "aupro_30_pct": 100.0 * metrics["aupro_30"],
        "small_aupro_05_pct": (100.0 * metrics["small_aupro_05"]) if metrics["small_aupro_05"] is not None else None,
        "small_frac_aupro_05_pct": (100.0 * metrics["small_frac_aupro_05"]) if metrics["small_frac_aupro_05"] is not None else None,
        "pixel_ap_pct": 100.0 * metrics["pixel_ap"],
        "pixel_auroc_pct": 100.0 * metrics["pixel_auroc"],
        "image_auroc_pct": 100.0 * metrics["image_auroc"],
        "image_ap_pct": 100.0 * metrics["image_ap"],
    }


def process_category(
    dataset: str,
    category: str,
    encoder: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    save_maps: bool = True,
    batch_size: int = 4,
) -> list[dict]:
    cat_key = f"{dataset}__{category}"
    ckpt_json = out_dir / "checkpoints" / f"{cat_key}.json"
    maps_npz = out_dir / "maps_cache" / f"{cat_key}.npz"
    if ckpt_json.exists() and (not save_maps or maps_npz.exists()):
        return json.loads(ckpt_json.read_text(encoding="utf-8"))

    raw_root = MVTEC_RAW if dataset == "mvtec_ad" else VISA_RAW
    manifest_path = ROOT / "manifests" / dataset / f"{category}.json"
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    t0 = perf_counter()
    # Extract features ONCE per category (both blocks 5..8 and 5..9 + global/early descriptors)
    build_feats = extract_single_pass_features(build_paths, encoder, device, pp, batch_size=batch_size, include_v1_v2=True)
    cal_paths = split["splits"]["calibration"]["paths"]
    cal_feats = extract_single_pass_features(cal_paths, encoder, device, pp, batch_size=batch_size, include_v1_v2=True)
    test_feats = extract_single_pass_features(test_paths, encoder, device, pp, batch_size=batch_size, include_v1_v2=True)
    ext_sec = perf_counter() - t0

    # Fit exact float64 PCA spectra on build tokens
    sp_sub_392 = fit_pca_spectrum(build_feats["sub_392"], device=device, ev_threshold=0.99)
    sp_sub_784 = fit_pca_spectrum(build_feats["sub_784"], device=device, ev_threshold=0.99)
    spectra_sub = [sp_sub_392, sp_sub_784]

    sp_b59_392 = fit_pca_spectrum(build_feats["v2_392"], device=device, ev_threshold=0.99)
    sp_b59_784 = fit_pca_spectrum(build_feats["v2_784"], device=device, ev_threshold=0.99)
    spectra_b59 = [sp_b59_392, sp_b59_784]

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Reference FP16 Full (same as Stage 1 top_fp16_full)
    # ------------------------------------------------------------------
    t_enc = perf_counter()
    enc_fp16 = encode_class_bank(spectra_sub, SubspaceCodecConfig(side_mode="top", codec="fp16", use_qr=True))
    enc_ms = (perf_counter() - t_enc) * 1000.0
    ld_fp16 = load_class_bank(enc_fp16["payload"], device, true_bases=enc_fp16["true_bases"])
    sc_fp16, mp_fp16 = score_multiscale_bank([test_feats["sub_392"], test_feats["sub_784"]], ld_fp16, device, batch_size=32)
    m_fp16 = evaluate_predictions(labels, masks_224, sc_fp16, mp_fp16, device, evaluator=evaluator)
    rows.append(_eval_record(dataset, category, "REF", "top_fp16_full", -1, enc_fp16, ld_fp16, m_fp16, enc_ms))
    if save_maps:
        cached_maps["top_fp16_full"] = mp_fp16.detach().cpu().numpy().astype(np.float16)

    # ------------------------------------------------------------------
    # Direction 1: Locked-core B+/v3 optimization arms
    # ------------------------------------------------------------------
    for tag, arm_name, b_kib in DIR1_SPECS:
        b_bytes = (b_kib * 1024) if b_kib is not None else None
        t_enc = perf_counter()
        enc = encode_dir1_arm(spectra_sub, arm_name, budget_bytes=b_bytes, device=device)
        enc_ms = (perf_counter() - t_enc) * 1000.0
        ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
        l392 = compute_build_spectral_leakage(sp_sub_392, ld["heads"][0]["Q"])
        l784 = compute_build_spectral_leakage(sp_sub_784, ld["heads"][1]["Q"])
        sc, mp = score_multiscale_bank([test_feats["sub_392"], test_feats["sub_784"]], ld, device, batch_size=32)
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        rows.append(_eval_record(dataset, category, "DIR1", tag, b_kib if b_kib else -1, enc, ld, met, enc_ms, l392, l784))
        if save_maps:
            cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    # ------------------------------------------------------------------
    # Direction 2: Next-Gen v4 architectures (blocks 5..9 + soft + blend + global/layout)
    # ------------------------------------------------------------------
    build_layout = compute_layout_descriptor(build_feats["v2_392"])
    cal_layout = compute_layout_descriptor(cal_feats["v2_392"])
    test_layout = compute_layout_descriptor(test_feats["v2_392"])

    # (tag, codec, use_gptq, use_soft, sharp_blend, use_global, budget_kib)
    v4_configs = [
        ("V4_b59_fp16_full", "fp16", False, False, False, False, None),
        ("V4_b59_int8_256k", "int8", False, False, False, False, 256),
        ("V4_b59_s2_full", "int4_dct", True, False, False, False, None),
        ("V4_b59_s2_64k", "int4_dct", True, False, False, False, 64),
        ("V4_soft_s2_full", "int4_dct", True, True, False, False, None),
        ("V4_soft_s2_256k", "int4_dct", True, True, False, False, 256),
        ("V4_soft_s2_64k", "int4_dct", True, True, False, False, 64),
        ("V4_soft_blend_256k", "int4_dct", True, True, True, False, 256),
        ("V4_soft_blend_64k", "int4_dct", True, True, True, False, 64),
        ("V4_global_256k", "int4_dct", True, True, True, True, 256),
        ("V4_global_full", "int4_dct", True, True, True, True, None),
    ]

    for tag, codec_name, use_gptq, use_soft, sharp_blend, use_global, b_kib in v4_configs:
        b_bytes = (b_kib * 1024) if b_kib is not None else None
        t_enc = perf_counter()

        if codec_name == "fp16":
            enc = encode_class_bank(spectra_b59, SubspaceCodecConfig(side_mode="minor", codec="fp16", use_qr=True))
        else:
            extras: dict[str, np.ndarray] = {}
            if use_global:
                reserve = 4500
                pre_budget = max(8192, b_bytes - reserve) if b_bytes is not None else None
                enc_pre = encode_v4_bank(
                    spectra_b59, codec=codec_name, use_gptq=use_gptq, use_soft_weights=use_soft,
                    budget_bytes=pre_budget, device=device,
                )
                ld_pre = load_class_bank(enc_pre["payload"], device, compute_diagnostics=False)
                cal_raw_maps = score_v4_raw_maps([cal_feats["v2_392"], cal_feats["v2_784"]], ld_pre, device, batch_size=32)
                cal_sc_map, _ = apply_v4_blend_and_score(cal_raw_maps, sharp_blend=sharp_blend)
                extras.update(fit_compact_global_layout_head(
                    build_feats["gd_v2"], build_feats["early_desc"], build_layout,
                    cal_feats["gd_v2"], cal_feats["early_desc"], cal_layout, cal_sc_map,
                ))

            enc = encode_v4_bank(
                spectra_b59,
                codec=codec_name,
                use_gptq=use_gptq,
                use_soft_weights=use_soft,
                budget_bytes=b_bytes,
                extra_arrays=extras if extras else None,
                device=device,
            )

        enc_ms = (perf_counter() - t_enc) * 1000.0
        ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])

        if codec_name == "fp16" or (not use_soft and not sharp_blend and not use_global):
            sc, mp = score_multiscale_bank([test_feats["v2_392"], test_feats["v2_784"]], ld, device, batch_size=32)
        else:
            rmaps = score_v4_raw_maps([test_feats["v2_392"], test_feats["v2_784"]], ld, device, batch_size=32)
            sc, mp = apply_v4_blend_and_score(rmaps, sharp_blend=sharp_blend)
            if use_global:
                sc = score_compact_global_layout_head(
                    sc, test_feats["gd_v2"], test_feats["early_desc"], test_layout, ld["extra_arrays"]
                )

        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        rows.append(_eval_record(dataset, category, "DIR2", tag, b_kib if b_kib else -1, enc, ld, met, enc_ms))
        if save_maps and tag in (
            "V4_b59_fp16_full", "V4_b59_int8_256k", "V4_b59_s2_64k",
            "V4_soft_s2_256k", "V4_soft_s2_64k", "V4_soft_blend_256k", "V4_soft_blend_64k",
            "V4_global_256k", "V4_global_full",
        ):
            cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    if save_maps:
        maps_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            maps_npz,
            masks=masks_224,
            labels=labels,
            valid_loc=valid_loc,
            **{f"map__{k}": v for k, v in cached_maps.items()},
        )

    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del build_feats, cal_feats, test_feats, evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{dataset}/{category}] done ({len(rows)} arms, feat={ext_sec:.1f}s)", flush=True)
    return rows


def check_parity(rows: list[dict]) -> list[dict]:
    """Compare B0 and C0 against Stage 1 reference CSVs."""
    ref = {}
    for csv_path in (REF_STAGE1_H12, REF_STAGE1_H4):
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ref[(r["dataset"], r["category"], r["tag"])] = r

    mapping = {
        "top_fp16_full": "top_fp16_full",
        "B0_int8_full": "adaptive_int8_full",
        "B0_int8_256k": "adaptive_int8_256k",
        "B0_int8_128k": "adaptive_int8_128k",
        "B0_int8_64k": "adaptive_int8_64k",
        "C0_dct2d_full": "adaptive_int4_dct_full",
        "C0_dct2d_128k": "adaptive_int4_dct_128k",
        "C0_dct2d_64k": "adaptive_int4_dct_64k",
    }
    diffs = []
    for r in rows:
        ref_tag = mapping.get(r["tag"])
        if not ref_tag:
            continue
        rr = ref.get((r["dataset"], r["category"], ref_tag))
        if not rr:
            continue
        byte_diff = int(r["raw_bytes"]) - int(rr["raw_bytes"])
        aupro_diff = float(r["aupro_05_pct"]) - float(rr["aupro_05_pct"])
        diffs.append({
            "dataset": r["dataset"],
            "category": r["category"],
            "tag": r["tag"],
            "ref_tag": ref_tag,
            "byte_diff": byte_diff,
            "aupro_diff_pp": aupro_diff,
            "new_aupro": float(r["aupro_05_pct"]),
            "ref_aupro": float(rr["aupro_05_pct"]),
        })
    return diffs


def summarize_macro(rows: list[dict]) -> list[dict]:
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(r["tag"], []).append(r)

    summary = []
    for tag, items in by_tag.items():
        mv = [x for x in items if x["dataset"] == "mvtec_ad"]
        vi = [x for x in items if x["dataset"] == "visa"]
        def _mean(xs, k):
            vals = [float(x[k]) for x in xs if x[k] is not None]
            return float(np.mean(vals)) if vals else None
        def _eq(k):
            m_val, v_val = _mean(mv, k), _mean(vi, k)
            if m_val is not None and v_val is not None:
                return 0.5 * (m_val + v_val)
            return m_val if m_val is not None else v_val

        summary.append({
            "direction": items[0]["direction"],
            "tag": tag,
            "budget_kib": items[0]["budget_kib"],
            "n_cats": len(items),
            "feasible_ok": sum(x["feasible"] for x in items),
            "rank_def_cnt": sum(x["rank_deficient_any"] for x in items),
            "raw_kib_eq": _eq("raw_kib"),
            "raw_kib_max": max(float(x["raw_kib"]) for x in items),
            "mvtec_aupro05": _mean(mv, "aupro_05_pct"),
            "visa_aupro05": _mean(vi, "aupro_05_pct"),
            "dev_aupro05": _eq("aupro_05_pct"),
            "dev_small_pro05": _eq("small_aupro_05_pct"),
            "dev_pixel_ap": _eq("pixel_ap_pct"),
            "dev_image_auroc": _eq("image_auroc_pct"),
            "encode_ms_mean": _mean(items, "encode_ms"),
            "load_ms_mean": _mean(items, "load_ms"),
            "leak_top_mean": 0.5 * ((_mean(mv, "leak_top_392") or 0) + (_mean(vi, "leak_top_784") or 0)),
        })
    return summary


def run_bootstrap_contrasts(out_dir: Path, categories: list[tuple[str, str]]) -> dict:
    contrasts = [
        ("C1_vs_C0_64k", "C1_dctL_64k", "C0_dct2d_64k"),
        ("S1_vs_C1_64k", "S1_mseclip_64k", "C1_dctL_64k"),
        ("S2_vs_C1_64k", "S2_gptq_64k", "C1_dctL_64k"),
        ("S2_vs_C0_64k", "S2_gptq_64k", "C0_dct2d_64k"),
        ("S2W_vs_C0_64k", "S2W_4060_64k", "C0_dct2d_64k"),
        ("S2W_vs_C0_128k", "S2W_4060_128k", "C0_dct2d_128k"),
        ("S2_vs_C1_full", "S2_gptq_full", "C1_dctL_full"),
        ("S2_full_vs_FP16", "S2_gptq_full", "top_fp16_full"),
        ("C0_full_vs_FP16", "C0_dct2d_full", "top_fp16_full"),
        ("B1_vs_B0_256k", "B1_noqr_256k", "B0_int8_256k"),
        ("V4_b59_vs_B0_256k", "V4_b59_int8_256k", "B0_int8_256k"),
        ("V4_soft_vs_B0_256k", "V4_soft_s2_256k", "B0_int8_256k"),
        ("V4_blend_vs_B0_256k", "V4_soft_blend_256k", "B0_int8_256k"),
        ("V4_blend_vs_FP16", "V4_soft_blend_256k", "top_fp16_full"),
        ("V4_b59_s2_64k_vs_C0_64k", "V4_b59_s2_64k", "C0_dct2d_64k"),
        ("V4_blend_64k_vs_C0_64k", "V4_soft_blend_64k", "C0_dct2d_64k"),
    ]

    # Load all maps_cache once
    mv_data: dict[str, dict] = {}
    vi_data: dict[str, dict] = {}
    for ds, cat in categories:
        npz_path = out_dir / "maps_cache" / f"{ds}__{cat}.npz"
        with np.load(npz_path) as z:
            d = {k: z[k] for k in z.files}
        if ds == "mvtec_ad":
            mv_data[cat] = d
        else:
            vi_data[cat] = d

    verdicts = {}
    for cname, tag_a, tag_b in contrasts:
        def _run_ds(ds_dict: dict[str, dict], seed: int) -> dict:
            items = []
            for cat, d in sorted(ds_dict.items()):
                items.append({
                    "category": cat,
                    "masks": d["masks"],
                    "labels": d["labels"],
                    "valid_loc": d["valid_loc"],
                    "maps_a": d[f"map__{tag_a}"],
                    "maps_b": d[f"map__{tag_b}"],
                })
            return paired_image_bootstrap(items, n_resamples=10_000, fpr_cap=0.05, seed=seed)

        res_mv = _run_ds(mv_data, seed=2031)
        res_vi = _run_ds(vi_data, seed=2032)
        eq_samples = 0.5 * (res_mv["macro_samples_pp"] + res_vi["macro_samples_pp"])
        verdicts[cname] = {
            "tag_a": tag_a,
            "tag_b": tag_b,
            "mvtec_delta_mean_pp": res_mv["macro_delta_mean_pp"],
            "mvtec_ci95": [res_mv["macro_ci95_low_pp"], res_mv["macro_ci95_high_pp"]],
            "visa_delta_mean_pp": res_vi["macro_delta_mean_pp"],
            "visa_ci95": [res_vi["macro_ci95_low_pp"], res_vi["macro_ci95_high_pp"]],
            "eq_macro_delta_mean_pp": float(np.mean(eq_samples)),
            "eq_macro_ci95": [float(np.percentile(eq_samples, 2.5)), float(np.percentile(eq_samples, 97.5))],
        }
        print(f"[BOOT] {cname}: EqMacro={verdicts[cname]['eq_macro_delta_mean_pp']:+.3f} pp {verdicts[cname]['eq_macro_ci95']}", flush=True)
    return verdicts


def benchmark_load_latency(device: torch.device) -> dict:
    """Measure isolated B0 vs B1 load latency (100 trials after 10 warmup) on bottle spectra."""
    split = load_locked_manifest_split(ROOT / "manifests" / "mvtec_ad" / "bottle.json", MVTEC_RAW, mask_size=(224, 224), preprocessing="center-crop")
    enc_model = load_offline_dinov2_b14(ENCODER_PATH, device)
    feats = extract_single_pass_features(split["splits"]["build"]["paths"][:32], enc_model, device, "center-crop", batch_size=4, include_v1_v2=False)
    sp0 = fit_pca_spectrum(feats["sub_392"], device=device)
    sp1 = fit_pca_spectrum(feats["sub_784"], device=device)
    out = {}
    for arm in ("B0", "B1"):
        for bk in (256, 64):
            enc = encode_dir1_arm([sp0, sp1], arm, budget_bytes=bk * 1024, device=device)
            payload = enc["payload"]
            for _ in range(10):
                load_class_bank(payload, device, compute_diagnostics=False)
            times = []
            for _ in range(100):
                ld = load_class_bank(payload, device, compute_diagnostics=False)
                times.append(ld["load_ms"])
            out[f"{arm}_{bk}k"] = {
                "p50_ms": float(np.percentile(times, 50)),
                "p95_ms": float(np.percentile(times, 95)),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("pilot6", "dev27"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / f"outputs_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_offline_dinov2_b14(ENCODER_PATH, device)

    cats = PILOT6 if args.scope == "pilot6" else DEV27
    all_rows: list[dict] = []
    for ds, cat in cats:
        rows = process_category(ds, cat, encoder, device, out_dir, save_maps=True, batch_size=args.batch_size)
        all_rows.extend(rows)

    write_csv(out_dir / "per_category.csv", all_rows)
    summary = summarize_macro(all_rows)
    write_csv(out_dir / "macro_summary.csv", summary)

    parity = check_parity(all_rows)
    write_csv(out_dir / "parity_check.csv", parity)
    max_byte_diff = max((abs(p["byte_diff"]) for p in parity), default=0)
    max_aupro_diff = max((abs(p["aupro_diff_pp"]) for p in parity), default=0.0)
    print(f"[PARITY] checked={len(parity)} max_byte_diff={max_byte_diff} max_aupro_diff={max_aupro_diff:.4f} pp", flush=True)

    if args.scope == "dev27" and not args.skip_bootstrap:
        verdicts = run_bootstrap_contrasts(out_dir, cats)
        (out_dir / "bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

    if args.scope == "pilot6":
        lat = benchmark_load_latency(device)
        (out_dir / "load_latency.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
        print("[LATENCY]", json.dumps(lat), flush=True)


if __name__ == "__main__":
    main()
