"""GPU Runner for V5 Breakthrough Mechanisms (hard8 pilot -> full Dev-27 + 10k bootstrap)."""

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
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)

from exp_codecs_and_v4 import (
    apply_v4_blend_and_score,
    compute_layout_descriptor,
    encode_v4_bank,
    fit_compact_global_layout_head,
    load_offline_dinov2_b14,
    score_compact_global_layout_head,
    score_v4_raw_maps,
)
from exp_v5_breakthrough import (
    apply_neighborhood_aggregation,
    apply_v5_map_fusion,
    calibrate_and_fuse_v5_maps,
    extract_v5_features,
    fit_pos_and_ctx_heads,
    score_pos_and_ctx_maps,
)

ROOT = Path(__file__).resolve().parent
MVTEC_RAW = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\cg-mix-experiment\data\mvtec_ad")
VISA_RAW = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\sota-competitors-benchmark\data\visa")
ENCODER_PATH = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\patchcore-hybrid-agreement\models\encoders-subspace\dinov2-base-reg4-block10-fp16.safetensors")

HARD8 = [
    ("mvtec_ad", "transistor"),
    ("mvtec_ad", "tile"),
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "screw"),
    ("visa", "pcb4"),
    ("visa", "pcb3"),
    ("visa", "pcb2"),
    ("visa", "chewinggum"),
]

DEV27 = [("mvtec_ad", c) for c in DATASET_SOURCES["mvtec_ad"]["categories"]] + [
    ("visa", c) for c in DATASET_SOURCES["visa"]["categories"]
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


def _record(dataset: str, category: str, tag: str, budget_kib: int, enc: dict, ld: dict, met: dict, enc_ms: float) -> dict:
    diags = ld["diagnostics"]
    return {
        "dataset": dataset,
        "category": category,
        "tag": tag,
        "budget_kib": budget_kib,
        "feasible": int(enc["feasible"]),
        "raw_bytes": enc["raw_bytes"],
        "raw_kib": enc["raw_bytes"] / 1024.0,
        "cols_392": enc["cols_per_scale"][0],
        "cols_784": enc["cols_per_scale"][1],
        "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
        "encode_ms": enc_ms,
        "load_ms": ld["load_ms"],
        "aupro_05_pct": 100.0 * met["aupro_05"],
        "aupro_30_pct": 100.0 * met["aupro_30"],
        "small_aupro_05_pct": (100.0 * met["small_aupro_05"]) if met["small_aupro_05"] is not None else None,
        "small_frac_aupro_05_pct": (100.0 * met["small_frac_aupro_05"]) if met["small_frac_aupro_05"] is not None else None,
        "pixel_ap_pct": 100.0 * met["pixel_ap"],
        "pixel_auroc_pct": 100.0 * met["pixel_auroc"],
        "image_auroc_pct": 100.0 * met["image_auroc"],
        "image_ap_pct": 100.0 * met["image_ap"],
    }


def run_category_v5(
    dataset: str,
    category: str,
    encoder: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    arm_set: str = "hard8",
    batch_size: int = 4,
) -> list[dict]:
    cat_key = f"{dataset}__{category}"
    ckpt_json = out_dir / "checkpoints" / f"{cat_key}.json"
    maps_npz = out_dir / "maps_cache" / f"{cat_key}.npz"
    if ckpt_json.exists() and maps_npz.exists():
        return json.loads(ckpt_json.read_text(encoding="utf-8"))

    raw_root = MVTEC_RAW if dataset == "mvtec_ad" else VISA_RAW
    manifest_path = ROOT / "manifests" / dataset / f"{category}.json"
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    cal_paths = split["splits"]["calibration"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    t0 = perf_counter()
    bf = extract_v5_features(build_paths, encoder, device, pp, batch_size=batch_size)
    cf = extract_v5_features(cal_paths, encoder, device, pp, batch_size=batch_size)
    tf = extract_v5_features(test_paths, encoder, device, pp, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    # Prepare coarse-only neighborhood aggregation (nb_392 = 0.25, nb_784 = 0.0 keeps 1px sharp!)
    b59_b392, b59_b784 = bf["b59_392"], bf["b59_784"]
    b59_c392, b59_c784 = cf["b59_392"], cf["b59_784"]
    b59_t392, b59_t784 = tf["b59_392"], tf["b59_784"]

    pyr_b392, pyr_b784 = bf["pyr_392"], bf["pyr_784"]
    pyr_c392, pyr_c784 = cf["pyr_392"], cf["pyr_784"]
    pyr_t392, pyr_t784 = tf["pyr_392"], tf["pyr_784"]

    nb392_b = apply_neighborhood_aggregation(pyr_b392, alpha=0.25)
    nb392_c = apply_neighborhood_aggregation(pyr_c392, alpha=0.25)
    nb392_t = apply_neighborhood_aggregation(pyr_t392, alpha=0.25)

    # Fit PCA spectra on build normal tokens
    sp_b59 = [fit_pca_spectrum(b59_b392, device=device), fit_pca_spectrum(b59_b784, device=device)]
    sp_nb392_pyr = [fit_pca_spectrum(nb392_b, device=device), fit_pca_spectrum(pyr_b784, device=device)]

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _run_plain(tag: str, spectra, test_toks, codec: str, b_kib: int | None):
        b_bytes = b_kib * 1024 if b_kib is not None else None
        t_e = perf_counter()
        if codec == "fp16":
            enc = encode_class_bank(spectra, SubspaceCodecConfig(side_mode="minor", codec="fp16", use_qr=True))
        else:
            enc = encode_v4_bank(spectra, codec=codec, use_gptq=(codec == "int4_dct"), use_soft_weights=False, budget_bytes=b_bytes, device=device)
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
        sc, mp = score_multiscale_bank(test_toks, ld, device, batch_size=32)
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        rows.append(_record(dataset, category, tag, b_kib if b_kib else -1, enc, ld, met, enc_ms))
        cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    def _run_headed(
        tag: str,
        spectra,
        build_392,
        cal_toks,
        test_toks,
        *,
        use_soft: bool = False,
        use_pos: bool = False,
        use_ctx: bool = False,
        w_pos: float = 0.30,
        w_ctx: float = 0.25,
        use_global: bool = False,
        b_kib: int | None = 256,
    ):
        b_bytes = b_kib * 1024 if b_kib is not None else None
        t_e = perf_counter()

        extras: dict[str, np.ndarray] = {}
        if use_pos or use_ctx:
            extras.update(fit_pos_and_ctx_heads(
                spectra[0], build_392, k_pos=32, grid_size=7,
                use_pos=use_pos, use_ctx=use_ctx, n_ctx_centers=192, device=device,
            ))
        if use_global:
            b_lay = compute_layout_descriptor(build_392)
            c_lay = compute_layout_descriptor(cal_toks[0])

        # Reserve space for extra arrays so base bank + extra_arrays <= budget_bytes
        reserve = sum(arr.nbytes for arr in extras.values()) + (4500 if use_global else 0) + 512
        pre_budget = max(8192, b_bytes - reserve) if b_bytes is not None else None
        enc_pre = encode_v4_bank(spectra, codec="int4_dct", use_gptq=True, use_soft_weights=use_soft, budget_bytes=pre_budget, device=device)
        ld_pre = load_class_bank(enc_pre["payload"], device, compute_diagnostics=False)

        # Calibrate map fusion & global head on calibration normal split
        cal_raw = score_v4_raw_maps(cal_toks, ld_pre, device, batch_size=32)
        _, cal_base_mp = apply_v4_blend_and_score(cal_raw, sharp_blend=False)
        cal_pos, cal_ctx = score_pos_and_ctx_maps(cal_toks[0], ld_pre["heads"][0]["mu"], extras, device, batch_size=32)
        r2_align = float(extras["pos_meta"].astype(np.float32)[3]) if "pos_meta" in extras else 0.0
        extras["v5_fusion"] = calibrate_and_fuse_v5_maps(
            cal_base_mp, cal_pos, cal_ctx, r2_align=r2_align, w_pos=w_pos, w_ctx=w_ctx
        )
        w_pos_eff = float(extras["v5_fusion"][4])
        cal_sc_fused, _ = apply_v5_map_fusion(cal_base_mp, cal_pos, cal_ctx, extras["v5_fusion"])

        if use_global:
            extras.update(fit_compact_global_layout_head(
                bf["gd_v2"], bf["early_desc"], b_lay,
                cf["gd_v2"], cf["early_desc"], c_lay, cal_sc_fused,
            ))

        enc = encode_v4_bank(
            spectra, codec="int4_dct", use_gptq=True, use_soft_weights=use_soft,
            budget_bytes=b_bytes, extra_arrays=extras, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])

        t_raw = score_v4_raw_maps(test_toks, ld, device, batch_size=32)
        _, t_base_mp = apply_v4_blend_and_score(t_raw, sharp_blend=False)
        t_pos, t_ctx = score_pos_and_ctx_maps(test_toks[0], ld["heads"][0]["mu"], ld["extra_arrays"], device, batch_size=32)
        sc, mp = apply_v5_map_fusion(t_base_mp, t_pos, t_ctx, ld["extra_arrays"]["v5_fusion"])

        if use_global:
            t_lay = compute_layout_descriptor(test_toks[0])
            sc = score_compact_global_layout_head(sc, tf["gd_v2"], tf["early_desc"], t_lay, ld["extra_arrays"])

        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        rec = _record(dataset, category, tag, b_kib if b_kib else -1, enc, ld, met, enc_ms)
        rec["r2_align"] = r2_align
        rec["w_pos_eff"] = w_pos_eff
        rows.append(rec)
        cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    # Baseline V4 (blocks 5..9 INT8 256k & FP16 full)
    _run_plain("V4_b59_fp16_full", sp_b59, [b59_t392, b59_t784], "fp16", None)
    _run_plain("V4_b59_int8_256k", sp_b59, [b59_t392, b59_t784], "int8", 256)

    # V5.1 refined arms (coarse-only nb_392=0.25 + pyr + shift-tolerant R2-gated pos + ctx_192)
    _run_plain("V51_nb392_pyr_256k", sp_nb392_pyr, [nb392_t, pyr_t784], "int8", 256)
    _run_plain("V51_combo_64k", sp_nb392_pyr, [nb392_t, pyr_t784], "int4_dct", 64)
    _run_headed(
        "V51_pos_gated_256k", sp_b59, b59_b392, [b59_c392, b59_c784], [b59_t392, b59_t784],
        use_pos=True, use_ctx=False, w_pos=0.35, use_global=False, b_kib=256,
    )
    _run_headed(
        "V51_combo_256k", sp_nb392_pyr, nb392_b, [nb392_c, pyr_c784], [nb392_t, pyr_t784],
        use_pos=True, use_ctx=True, w_pos=0.35, w_ctx=0.20, use_global=True, b_kib=256,
    )
    _run_headed(
        "V51_combo_soft_256k", sp_nb392_pyr, nb392_b, [nb392_c, pyr_c784], [nb392_t, pyr_t784],
        use_soft=True, use_pos=True, use_ctx=True, w_pos=0.35, w_ctx=0.20, use_global=True, b_kib=256,
    )

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del bf, cf, tf, evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{dataset}/{category}] done ({len(rows)} arms, feat={ext_sec:.1f}s)", flush=True)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(r["tag"], []).append(r)
    out = []
    for tag, items in by_tag.items():
        mv = [x for x in items if x["dataset"] == "mvtec_ad"]
        vi = [x for x in items if x["dataset"] == "visa"]
        def _mean(xs, k):
            vals = [float(x[k]) for x in xs if x[k] is not None]
            return float(np.mean(vals)) if vals else None
        def _eq(k):
            m, v = _mean(mv, k), _mean(vi, k)
            return 0.5 * (m + v) if (m is not None and v is not None) else (m if m is not None else v)
        out.append({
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
        })
    return out


def run_bootstrap(out_dir: Path, cats: list[tuple[str, str]], contrasts: list[tuple[str, str, str]]) -> dict:
    mv_data, vi_data = {}, {}
    for ds, cat in cats:
        with np.load(out_dir / "maps_cache" / f"{ds}__{cat}.npz") as z:
            d = {k: z[k] for k in z.files}
        if ds == "mvtec_ad":
            mv_data[cat] = d
        else:
            vi_data[cat] = d

    verdicts = {}
    for cname, tag_a, tag_b in contrasts:
        def _ds(ds_dict, seed):
            items = [{
                "category": cat, "masks": d["masks"], "labels": d["labels"], "valid_loc": d["valid_loc"],
                "maps_a": d[f"map__{tag_a}"], "maps_b": d[f"map__{tag_b}"],
            } for cat, d in sorted(ds_dict.items())]
            return paired_image_bootstrap(items, n_resamples=10_000, fpr_cap=0.05, seed=seed)
        rm = _ds(mv_data, 5001)
        rv = _ds(vi_data, 5002)
        eq = 0.5 * (rm["macro_samples_pp"] + rv["macro_samples_pp"])
        verdicts[cname] = {
            "tag_a": tag_a, "tag_b": tag_b,
            "mvtec_delta_mean_pp": rm["macro_delta_mean_pp"],
            "mvtec_ci95": [rm["macro_ci95_low_pp"], rm["macro_ci95_high_pp"]],
            "visa_delta_mean_pp": rv["macro_delta_mean_pp"],
            "visa_ci95": [rv["macro_ci95_low_pp"], rv["macro_ci95_high_pp"]],
            "eq_macro_delta_mean_pp": float(np.mean(eq)),
            "eq_macro_ci95": [float(np.percentile(eq, 2.5)), float(np.percentile(eq, 97.5))],
        }
        print(f"[BOOT] {cname}: EqMacro={verdicts[cname]['eq_macro_delta_mean_pp']:+.3f} pp {verdicts[cname]['eq_macro_ci95']}", flush=True)
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("hard8", "dev27"), required=True)
    parser.add_argument("--out-suffix", default="v51")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = ROOT / f"outputs_{args.out_suffix}_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_offline_dinov2_b14(ENCODER_PATH, device)

    cats = HARD8 if args.scope == "hard8" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v5(ds, cat, encoder, device, out_dir, arm_set=args.scope, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))

    if args.scope == "dev27":
        contrasts = [
            ("V51_nbpyr_vs_V4_256k", "V51_nb392_pyr_256k", "V4_b59_int8_256k"),
            ("V51_pos_vs_V4_256k", "V51_pos_gated_256k", "V4_b59_int8_256k"),
            ("V51_combo_vs_V4_256k", "V51_combo_256k", "V4_b59_int8_256k"),
            ("V51_combo_soft_vs_V4_256k", "V51_combo_soft_256k", "V4_b59_int8_256k"),
            ("V51_combo_64k_vs_V4_256k", "V51_combo_64k", "V4_b59_int8_256k"),
        ]
        verdicts = run_bootstrap(out_dir, cats, contrasts)
        (out_dir / "bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
