"""Final Dev-27 Validation & 10,000-Resample Paired Bootstrap Runner for V14 Champion Architecture.

Evaluates 5 final arms across all 27 Dev categories (15 MVTec AD + 12 VisA):
  1. V14_final_singlepass_256k      (<= 256 KiB raw SC3B, single-pass, All-4 Heavy-Tail QCal, w_cnn=0.48, t=1.6, s=0.40)
  2. V14_final_autohflip_256k       (<= 256 KiB raw SC3B, Arm 1 + 0-Byte Calibration-Gated Auto-Symmetry H-Flip TTA)
  3. V14_final_w55_autohflip_256k   (<= 256 KiB raw SC3B, w_cnn=0.55, t=1.7 + All-4 Heavy-Tail QCal + Auto-HFlip)
  4. V14_final_autohflip_128k       (<= 128 KiB raw SC3B, 2x smaller ultra-compact Tri-Hybrid + Auto-HFlip)
  5. V14_final_autohflip_64k        (<=  64 KiB raw SC3B, 4x smaller extreme-compact Tri-Hybrid + Auto-HFlip)

Runs 10,000-resample paired image-cluster bootstrap against prior Dev-27 references:
  - V7_dual_v3b59_896_w45_256k, V7_dual_v3b59_896_w35_128k, V7_dual_v3b59_896_w35_64k, V4_b59_int8_256k (outputs_v7_dev27)
  - V6_dual_l2_w25_256k, V6_l2norm_s2_64k (outputs_v6_dev27)
  - B0_int8_256k, top_fp16_full (outputs_dev27)

Banks are fitted on normal images only (`build` + `calibration`). Settings were chosen on Dev test labels, so Dev-27 is a
development result, not a held-out one. Raw uncompressed SC3B <= budget_kib.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import fit_pca_spectrum

from exp_codecs_and_v4 import load_offline_dinov2_b14
from run_v6_dual import (
    DEV27,
    ENC_V2_PATH,
    ENC_V3_PATH,
    MVTEC_RAW,
    VISA_RAW,
    load_offline_dinov3_b16,
    write_csv,
)
from run_v7_breakthrough import PILOT10, _load_v7_heads, encode_v7_bank, score_v7_bank
from run_v10_breakthrough import smooth_tokens_3x3
from run_v11_breakthrough import (
    ENC_WRN50_PATH,
    load_offline_wrn50_l12,
    load_v11_bank,
)
from run_v13_breakthrough import extract_v13_features
from run_v14_breakthrough import (
    encode_v14_bank,
    score_v14_bank,
    summarize,
)

from exp_paths import STAGE1_MAPS_CACHE, locked_manifest, run_fingerprint
from exp_small_bootstrap import category_deltas, protocol_verdict

ROOT = Path(__file__).resolve().parent


def run_category_v14_final(
    dataset: str,
    category: str,
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    enc_cnn: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    batch_size: int = 4,
) -> list[dict]:
    ckpt_json = out_dir / "checkpoints" / f"{dataset}__{category}.json"
    maps_npz = out_dir / "maps_cache" / f"{dataset}__{category}.npz"
    fingerprint = run_fingerprint(locked_manifest(dataset, category))
    if ckpt_json.exists() and maps_npz.exists():
        saved = json.loads(ckpt_json.read_text(encoding="utf-8"))
        if isinstance(saved, dict) and saved.get("fingerprint") == fingerprint:
            return saved["rows"]
        raise RuntimeError(f"{ckpt_json} was written by different code; move {out_dir.name} away before rerunning")

    raw_root = MVTEC_RAW if dataset == "mvtec_ad" else VISA_RAW
    manifest_path = locked_manifest(dataset, category)
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    cal_paths = split["splits"]["calibration"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    t0 = perf_counter()
    bf = extract_v13_features(build_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, extract_hflip_tta=False, batch_size=batch_size)
    cf = extract_v13_features(cal_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, extract_hflip_tta=True, batch_size=batch_size)
    tf = extract_v13_features(test_paths, enc_v2, enc_v3, enc_cnn, device, pp, extract_shift_tta=False, extract_hflip_tta=True, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_v3_896 = fit_pca_spectrum(bf["v3_896"], device=device)
    sp_cnn = fit_pca_spectrum(bf["cnn_448"], device=device)

    bf_nb392 = smooth_tokens_3x3(bf["v2_392"], 0.6)
    cf_nb392 = smooth_tokens_3x3(cf["v2_392"], 0.6)
    tf_nb392 = smooth_tokens_3x3(tf["v2_392"], 0.6)
    cf_nb392_hf = smooth_tokens_3x3(cf["v2_392_hf"], 0.6)
    tf_nb392_hf = smooth_tokens_3x3(tf["v2_392_hf"], 0.6)
    sp_nb392 = fit_pca_spectrum(bf_nb392, device=device)

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rs4 = [sp_v2_392, sp_v2_784, sp_v3_896, sp_cnn]
    cs4 = [sp_nb392, sp_v2_784, sp_v3_896, None]
    br4 = [bf["v2_392"], bf["v2_784"], bf["v3_896"], bf["cnn_448"]]
    bc4 = [bf_nb392, bf["v2_784"], bf["v3_896"], None]
    cr4 = [cf["v2_392"], cf["v2_784"], cf["v3_896"], cf["cnn_448"]]
    cc4 = [cf_nb392, cf["v2_784"], cf["v3_896"], None]
    tr4 = [tf["v2_392"], tf["v2_784"], tf["v3_896"], tf["cnn_448"]]
    tc4 = [tf_nb392, tf["v2_784"], tf["v3_896"], None]

    cal_hf_r = [cf["v2_392_hf"], cf["v2_784_hf"], cf["v3_896_hf"], cf["cnn_448_hf"]]
    cal_hf_c = [cf_nb392_hf, cf["v2_784_hf"], cf["v3_896_hf"], None]
    tst_hf_r = [tf["v2_392_hf"], tf["v2_784_hf"], tf["v3_896_hf"], tf["cnn_448_hf"]]
    tst_hf_c = [tf_nb392_hf, tf["v2_784_hf"], tf["v3_896_hf"], None]

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _run_arm(tag: str, budget_kib: int, **kw) -> None:
        t_e = perf_counter()
        use_hf = kw.get("use_hf", True)
        cw = kw.get("cw", (0.28, 0.16, 0.16, 0.0))
        use_pos = kw.get("use_pos", True)
        use_gh = kw.get("use_gh", True)
        enc = encode_v14_bank(
            rs4, cs4, br4, bc4, cr4, cc4,
            cal_raw_hf=(cal_hf_r if use_hf else None),
            cal_ctx_hf=(cal_hf_c if use_hf else None),
            auto_hflip_thresh=0.14,
            pos_sp_a=sp_v2_392,
            pos_build_a=bf["v2_392"],
            pos_cal_a=cf["v2_392"],
            build_v2_d=(bf["v2_deep"] if use_gh else None),
            build_v2_e=(bf["v2_early"] if use_gh else None),
            build_v3_d=(bf["v3_deep"] if use_gh else None),
            cal_v2_d=(cf["v2_deep"] if use_gh else None),
            cal_v2_e=(cf["v2_early"] if use_gh else None),
            cal_v3_d=(cf["v3_deep"] if use_gh else None),
            scale_weights=kw["sw"], alloc_weights=kw["aw"], ctx_weights=cw,
            tail_div_per_scale=(2.5, 2.5, 2.5, 2.5),
            ctx_dims=kw.get("ctx_dims", 32), n_centers=kw.get("n_centers", 512),
            use_pos_head=use_pos, pos_weight=0.65, pos_max_mult=1.00,
            cnn_gate_alpha=0.0, cnn_gate_t=kw.get("gt", 1.6), cnn_gate_s=0.40,
            cnn_softcap=0.0, use_ghead=use_gh, gh_ks=kw.get("gh_ks", (12, 8, 12)),
            budget_bytes=budget_kib * 1024, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_v11_bank(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v14_bank(
            tr4, tc4, ld, device,
            test_raw_hf=(tst_hf_r if use_hf else None),
            test_ctx_hf=(tst_hf_c if use_hf else None),
            pos_tok_a=(tf["v2_392"] if use_pos else None),
            v2_deep=(tf["v2_deep"] if use_gh else None),
            v2_early=(tf["v2_early"] if use_gh else None),
            v3_deep=(tf["v3_deep"] if use_gh else None),
            ctx_weights=cw, cnn_scale_idx=3,
            cnn_gate_alpha=0.0, cnn_gate_t=kw.get("gt", 1.6), cnn_gate_s=0.40,
            cnn_softcap=0.0, pos_weight=0.65, pos_max_mult=1.00,
            batch_size=32,
        )
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        diags = ld["diagnostics"]
        rows.append({
            "dataset": dataset,
            "category": category,
            "tag": tag,
            "budget_kib": budget_kib,
            "feasible": int(enc["feasible"]),
            "raw_bytes": enc["raw_bytes"],
            "raw_kib": enc["raw_bytes"] / 1024.0,
            "cols": "/".join(str(c) for c in enc["cols_per_scale"]),
            "full_ranks": "/".join(str(c) for c in enc["full_ranks"]),
            "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
            "hflip_on": int(enc["enable_hflip"]),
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
        })
        cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    # 1. 256 KiB Single-Pass Final Champion (no TTA)
    _run_arm(
        "V14_final_singlepass_256k", 256,
        sw=(0.18, 0.30, 0.36, 0.48), aw=(0.18, 0.30, 0.37, 0.15),
        gt=1.6, use_hf=False,
    )
    # 2. 256 KiB Auto-HFlip Final Champion (All-4 Heavy-Tail + Tight Gate w=0.48 + Auto-HFlip)
    _run_arm(
        "V14_final_autohflip_256k", 256,
        sw=(0.18, 0.30, 0.36, 0.48), aw=(0.18, 0.30, 0.37, 0.15),
        gt=1.6, use_hf=True,
    )
    # 3. 256 KiB w=0.55, t=1.7 + Auto-HFlip
    _run_arm(
        "V14_final_w55_autohflip_256k", 256,
        sw=(0.18, 0.30, 0.36, 0.55), aw=(0.18, 0.30, 0.37, 0.15),
        gt=1.7, use_hf=True,
    )
    # 4. 128 KiB Ultra-Compact Final (2x smaller raw SC3B; coarse-only ctx + compact dual GlobalHead -> 2x more U_minor rank)
    _run_arm(
        "V14_final_autohflip_128k", 128,
        sw=(0.18, 0.30, 0.36, 0.48), aw=(0.18, 0.30, 0.38, 0.14),
        cw=(0.24, 0.0, 0.0, 0.0), ctx_dims=16, n_centers=256,
        gh_ks=(4, 0, 4), gt=1.6, use_hf=True,
    )
    # 5. 64 KiB Extreme-Compact Final (4x smaller raw SC3B; pure Tri-Hybrid S_minor, pos_gate still guards Auto-HFlip)
    _run_arm(
        "V14_final_autohflip_64k", 64,
        sw=(0.18, 0.30, 0.36, 0.48), aw=(0.17, 0.32, 0.39, 0.12),
        cw=(0.0, 0.0, 0.0, 0.0), ctx_dims=16, n_centers=128,
        use_pos=False, use_gh=False, gt=1.6, use_hf=True,
    )

    # Also cache exact V7 reference maps on the already-extracted features so paired bootstrap runs self-contained.
    v7_specs = [sp_v2_392, sp_v2_784, sp_v3_896]
    v7_toks = [tf["v2_392"], tf["v2_784"], tf["v3_896"]]
    for v7_tag, v7_sw, v7_bk in (
        ("V7_dual_v3b59_896_w45_256k", (0.20, 0.35, 0.45), 256),
        ("V7_dual_v3b59_896_w35_128k", (0.25, 0.40, 0.35), 128),
        ("V7_dual_v3b59_896_w35_64k",  (0.25, 0.40, 0.35), 64),
    ):
        v7_enc = encode_v7_bank(
            v7_specs, codec="int4_dct", use_gptq=True, scale_weights=v7_sw, alloc_weights=v7_sw,
            norm_balance_mode="matched_minor", whiten_beta=0.0, whiten_alpha=0.0, fusion_mode="linear",
            cal_tokens_per_scale=None, budget_bytes=v7_bk * 1024, device=device,
        )
        v7_ld = _load_v7_heads(v7_enc["payload"], device, compute_diagnostics=False)
        _, v7_mp = score_v7_bank(v7_toks, v7_ld, device, fusion_mode="linear", batch_size=32)
        cached_maps[v7_tag] = v7_mp.detach().cpu().numpy().astype(np.float16)

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps({"fingerprint": fingerprint, "rows": rows}, indent=2), encoding="utf-8")

    hf_flag = rows[1]["hflip_on"]
    del bf, cf, tf, bf_nb392, cf_nb392, tf_nb392, cf_nb392_hf, tf_nb392_hf, evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{dataset}/{category}] done ({len(rows)} arms, hflip={hf_flag}, feat={ext_sec:.1f}s)", flush=True)
    return rows


def run_bootstrap_v14(out_dir: Path, cats: list[tuple[str, str]]) -> dict:
    mv_data, vi_data = {}, {}
    ref_v4_dir = ROOT / "outputs_dev27" / "maps_cache"
    ref_v6_dir = ROOT / "outputs_v6_dev27" / "maps_cache"
    ref_v7_dir = ROOT / "outputs_v7_dev27" / "maps_cache"

    for ds, cat in cats:
        with np.load(out_dir / "maps_cache" / f"{ds}__{cat}.npz") as z:
            d = {k: z[k] for k in z.files}
        if (ref_v4_dir / f"{ds}__{cat}.npz").exists():
            with np.load(ref_v4_dir / f"{ds}__{cat}.npz") as rz:
                for k in ("map__top_fp16_full", "map__B0_int8_256k"):
                    if k in rz.files:
                        d[k] = rz[k]
        elif (STAGE1_MAPS_CACHE / f"{ds}__{cat}_maps.npz").exists():
            with np.load(STAGE1_MAPS_CACHE / f"{ds}__{cat}_maps.npz") as rz:
                if "h1__top_fp16" in rz.files and np.array_equal(rz["masks"], d["masks"]):
                    d["map__top_fp16_full"] = rz["h1__top_fp16"]
                if "h2_256__adaptive_int8" in rz.files and np.array_equal(rz["masks"], d["masks"]):
                    d["map__B0_int8_256k"] = rz["h2_256__adaptive_int8"]
        if (ref_v6_dir / f"{ds}__{cat}.npz").exists():
            with np.load(ref_v6_dir / f"{ds}__{cat}.npz") as rz6:
                for k in ("map__V6_dual_l2_w25_256k", "map__V6_l2norm_s2_64k"):
                    if k in rz6.files:
                        d[k] = rz6[k]
        if (ref_v7_dir / f"{ds}__{cat}.npz").exists():
            with np.load(ref_v7_dir / f"{ds}__{cat}.npz") as rz7:
                for k in (
                    "map__V4_b59_int8_256k",
                    "map__V7_dual_v3b59_896_w45_256k",
                    "map__V7_dual_v3b59_896_w35_128k",
                    "map__V7_dual_v3b59_896_w35_64k",
                ):
                    if k in rz7.files:
                        d[k] = rz7[k]
        if ds == "mvtec_ad":
            mv_data[cat] = d
        else:
            vi_data[cat] = d

    contrasts = [
        ("V14_autohflip_256k_vs_V7_w45_256k", "V14_final_autohflip_256k", "V7_dual_v3b59_896_w45_256k"),
        ("V14_autohflip_256k_vs_V6_w25_256k", "V14_final_autohflip_256k", "V6_dual_l2_w25_256k"),
        ("V14_autohflip_256k_vs_V4_b59_256k", "V14_final_autohflip_256k", "V4_b59_int8_256k"),
        ("V14_autohflip_256k_vs_B0_256k", "V14_final_autohflip_256k", "B0_int8_256k"),
        ("V14_autohflip_256k_vs_top_fp16_full", "V14_final_autohflip_256k", "top_fp16_full"),
        ("V14_autohflip_256k_vs_V14_singlepass_256k", "V14_final_autohflip_256k", "V14_final_singlepass_256k"),
        ("V14_singlepass_256k_vs_V7_w45_256k", "V14_final_singlepass_256k", "V7_dual_v3b59_896_w45_256k"),
        ("V14_singlepass_256k_vs_V4_b59_256k", "V14_final_singlepass_256k", "V4_b59_int8_256k"),
        ("V14_w55_256k_vs_V14_autohflip_256k", "V14_final_w55_autohflip_256k", "V14_final_autohflip_256k"),
        ("V14_w55_256k_vs_V7_w45_256k", "V14_final_w55_autohflip_256k", "V7_dual_v3b59_896_w45_256k"),
        ("V14_128k_vs_V7_w45_256k", "V14_final_autohflip_128k", "V7_dual_v3b59_896_w45_256k"),
        ("V14_128k_vs_V7_128k", "V14_final_autohflip_128k", "V7_dual_v3b59_896_w35_128k"),
        ("V14_64k_vs_V7_w45_256k", "V14_final_autohflip_64k", "V7_dual_v3b59_896_w45_256k"),
        ("V14_64k_vs_V7_64k", "V14_final_autohflip_64k", "V7_dual_v3b59_896_w35_64k"),
        ("V14_64k_vs_V4_b59_256k", "V14_final_autohflip_64k", "V4_b59_int8_256k"),
    ]
    verdicts = {}
    for cname, tag_a, tag_b in contrasts:
        if any(f"map__{tag_b}" not in d for d in mv_data.values()) or any(f"map__{tag_b}" not in d for d in vi_data.values()):
            continue

        def _ds(ds_dict, seed):
            items = [{
                "category": cat, "masks": d["masks"], "labels": d["labels"], "valid_loc": d["valid_loc"],
                "maps_a": d[f"map__{tag_a}"], "maps_b": d[f"map__{tag_b}"],
            } for cat, d in sorted(ds_dict.items())]
            return paired_image_bootstrap(items, n_resamples=10_000, fpr_cap=0.05, seed=seed)

        rm = _ds(mv_data, 14001)
        rv = _ds(vi_data, 14002)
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
        v = verdicts[cname]
        v["protocol_verdict"] = {
            "eq_macro": protocol_verdict(*v["eq_macro_ci95"]),
            "mvtec_ad": protocol_verdict(*v["mvtec_ci95"]),
            "visa": protocol_verdict(*v["visa_ci95"]),
        }
        small = {}
        for ds, ds_dict, seed in (("mvtec_ad", mv_data, 14003), ("visa", vi_data, 14004)):
            rng = np.random.default_rng(seed)
            small[ds] = np.nanmean([
                category_deltas(
                    d["masks"][d["valid_loc"]], d[f"map__{tag_a}"][d["valid_loc"]], d[f"map__{tag_b}"][d["valid_loc"]], rng
                )[1][1]
                for _, d in sorted(ds_dict.items())
            ], axis=0)
        small["eq_macro"] = 0.5 * (small["mvtec_ad"] + small["visa"])
        v["small_aupro_05"] = {}
        for k, s in small.items():
            valid = s[np.isfinite(s)]
            lo, hi = (float(x) for x in np.percentile(valid, [2.5, 97.5]))
            v["small_aupro_05"][k] = {
                "delta_mean_pp": float(np.mean(valid)),
                "ci95": [lo, hi],
                "verdict": protocol_verdict(lo, hi),
            }
        print(f"[BOOT] {cname}: EqMacro={verdicts[cname]['eq_macro_delta_mean_pp']:+.3f} pp {verdicts[cname]['eq_macro_ci95']}", flush=True)
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("pilot10", "dev27"), default="dev27")
    parser.add_argument("--categories", default="", help="Optional comma-separated dataset/category subset (e.g. mvtec_ad/toothbrush,visa/pcb4)")
    parser.add_argument("--out-dir", default="", help="Optional output directory override")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / f"outputs_v14_final_{args.scope}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)
    enc_cnn = load_offline_wrn50_l12(ENC_WRN50_PATH, device)

    if args.categories:
        cats = [tuple(x.strip().split("/", 1)) for x in args.categories.split(",") if x.strip()]
    else:
        cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v14_final(ds, cat, enc_v2, enc_v3, enc_cnn, device, out_dir, batch_size=args.batch_size))

    if not args.categories:
        write_csv(out_dir / "per_category.csv", all_rows)
        write_csv(out_dir / "macro_summary.csv", summarize(all_rows))

        if args.scope == "dev27":
            verdicts = run_bootstrap_v14(out_dir, cats)
            (out_dir / "bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
