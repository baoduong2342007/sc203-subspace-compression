"""Stage 1 & Stage 2 Unified Dev Runner (MVTec AD 15 + VisA 12) on Colab L4.

Extracts single-pass DINOv2-B/14 features ONCE per category and runs:
  - Stage 1: v1 vs v2 (fixed nested sel_128), H1/H2 ({top, minor, adaptive} x {fp16, int8}
             full-rank + 64/128/256/512 KiB), H4 Codec Shootout (Raw INT4 vs 2D-DCT-INT4 + QR)
  - Stage 2: v2 2x2 ablation, v3 Full Ablation M0->M5, VisA min_area (0/4/16 px, Q25 vs <0.5%)
  - Final:   10,000 paired image-cluster bootstrap verdicts + CSVs + Figures + STAGE2_CHECKPOINT_REPORT.md
"""

from __future__ import annotations

import argparse
import csv
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from sc203_bplus import PROTOCOL_VERSION
from sc203_bplus.ablation_heads import nested_subsample_indices, run_v3_system_ablation_variant
from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    expected_mask_geometry,
    load_locked_manifest_split,
    validate_npz_mask_geometry,
)
from sc203_bplus.features import extract_single_pass_features, load_dinov2_encoder
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)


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


def _eval_and_pack_record(
    dataset: str,
    category: str,
    tag: str,
    group: str,
    cfg: SubspaceCodecConfig,
    enc: dict,
    loaded: dict,
    metrics: dict,
    *,
    extra_fields: dict | None = None,
) -> dict:
    diags = loaded["diagnostics"]
    sin_vals = [d["sin_theta_max"] for d in diags if d["sin_theta_max"] is not None]
    rec = {
        "dataset": dataset,
        "category": category,
        "group": group,
        "tag": tag,
        "side_mode": cfg.side_mode,
        "codec": cfg.codec,
        "minor_strategy": cfg.minor_strategy,
        "allocation_mode": cfg.allocation_mode,
        "budget_kib": (cfg.budget_bytes // 1024) if cfg.budget_bytes is not None else -1,
        "feasible": enc["feasible"],
        "raw_bytes": enc["raw_bytes"],
        "raw_kib": enc["raw_bytes"] / 1024.0,
        "zip_kib": enc["zip_bytes"] / 1024.0,
        "basis_kib": enc["basis_only_bytes"] / 1024.0,
        "cols_392": enc["cols_per_scale"][0],
        "cols_784": enc["cols_per_scale"][1],
        "full_392": enc["full_ranks"][0],
        "full_784": enc["full_ranks"][1],
        "side_392": enc["sides_per_scale"][0],
        "side_784": enc["sides_per_scale"][1],
        "minor_used_any": int("minor" in enc["sides_per_scale"]),
        "minor_used_both": int(all(s == "minor" for s in enc["sides_per_scale"])),
        "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
        "orthonorm_err_max": max(d["orthonorm_fro_err"] for d in diags),
        "sin_theta_max": max(sin_vals) if sin_vals else None,
        "load_ms": loaded["load_ms"],
        "q_vram_kib": loaded["q_vram_bytes"] / 1024.0,
        "aupro_05_pct": 100.0 * metrics["aupro_05"],
        "aupro_30_pct": 100.0 * metrics["aupro_30"],
        "small_aupro_05_pct": (100.0 * metrics["small_aupro_05"]) if metrics["small_aupro_05"] is not None else None,
        "small_frac_aupro_05_pct": (100.0 * metrics["small_frac_aupro_05"]) if metrics["small_frac_aupro_05"] is not None else None,
        "pixel_ap_pct": 100.0 * metrics["pixel_ap"],
        "pixel_auroc_pct": 100.0 * metrics["pixel_auroc"],
        "image_auroc_pct": (100.0 * metrics["image_auroc"]) if metrics["image_auroc"] is not None else None,
        "image_ap_pct": (100.0 * metrics["image_ap"]) if metrics["image_ap"] is not None else None,
    }
    if extra_fields:
        rec.update(extra_fields)
    return rec


def _compute_orig_mask_area_fracs_512(orig_mask_paths: list[Path | None], masks_512: np.ndarray) -> np.ndarray:
    """Compute per-connected-region true original-resolution area fraction for <0.5% audit."""
    fracs: list[float] = []
    for idx, mp in enumerate(orig_mask_paths):
        m512 = masks_512[idx]
        if not m512.any():
            continue
        labeled, count = ndimage.label(m512, structure=np.ones((3, 3), dtype=bool))
        if mp is not None and mp.exists():
            with Image.open(mp) as im:
                orig_arr = np.asarray(im.convert("L")) > 0
            orig_h, orig_w = orig_arr.shape
            orig_pix = float(orig_h * orig_w)
            scale_ratio = orig_pix / float(m512.shape[0] * m512.shape[1])
            for rid in range(1, count + 1):
                area_512 = float((labeled == rid).sum())
                # Map region area proportionally back to original pixel fraction (exact up to resize quantization)
                fracs.append(min(1.0, (area_512 * scale_ratio) / orig_pix))
        else:
            for rid in range(1, count + 1):
                fracs.append(float((labeled == rid).mean()))
    return np.asarray(fracs, dtype=np.float64)


def process_category(
    dataset: str,
    category: str,
    raw_root: Path,
    manifest_path: Path,
    encoder: torch.nn.Module,
    device: torch.device,
    maps_cache_dir: Path,
    ckpt: AtomicDriveCheckpoint,
) -> dict:
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    cal_paths = split["splits"]["calibration"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    key_spec = {
        "protocol": PROTOCOL_VERSION,
        "dataset": dataset,
        "category": category,
        "manifest_sha256": split["manifest_sha256"],
        "n_build": len(build_paths),
        "n_cal": len(cal_paths),
        "n_test": len(test_paths),
        "backbone": "dinov2-b14-reg4",
        "scales": [392, 784],
    }
    if pp != "full-frame":
        key_spec["mask_preprocessing"] = pp
    unit_id = f"dev/{dataset}__{category}"
    maps_npz_path = maps_cache_dir / f"{dataset}__{category}_maps.npz"

    cached = ckpt.load(unit_id, key_spec)
    if cached is not None and maps_npz_path.exists():
        npz_ok = True
        try:
            with np.load(maps_npz_path, allow_pickle=False) as z_chk:
                validate_npz_mask_geometry(z_chk, dataset, maps_npz_path)
        except ValueError:
            npz_ok = False
        if npz_ok:
            print(f"[SKIP DONE] {dataset}/{category}", flush=True)
            return cached

    t0 = perf_counter()
    print(f"\n>>> [RUN] {dataset}/{category} (build={len(build_paths)}, cal={len(cal_paths)}, test={len(test_paths)})", flush=True)

    # 1. Single-pass feature extraction backed by SSD memmap (peak CPU RAM < 1.5 GB on T4!)
    tmp_mm_root = Path("/content/work/tmp_feats") / f"{dataset}__{category}"
    if tmp_mm_root.exists():
        shutil.rmtree(tmp_mm_root, ignore_errors=True)
    bf = extract_single_pass_features(build_paths, encoder, device, pp, batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm_root / "build")
    cf = extract_single_pass_features(cal_paths, encoder, device, pp, batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm_root / "cal")
    tf = extract_single_pass_features(test_paths, encoder, device, pp, batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm_root / "test")
    extract_sec = perf_counter() - t0
    print(f"    1-pass extraction (SSD memmap) done in {extract_sec:.1f}s", flush=True)

    ev224 = ExtendedLocalization(masks_224[valid_loc] if not valid_loc.all() else masks_224, min_small_area=0).on_device(device)
    crop_aud = split["mask_crop_audit"]
    if crop_aud["n_clipped_by_crop"] > 0 or crop_aud["n_emptied_by_crop"] > 0:
        print(
            f"    [mask_crop_audit] pp={pp} clipped={crop_aud['n_clipped_by_crop']}/{crop_aud['n_defect_with_mask']} "
            f"emptied={crop_aud['n_emptied_by_crop']}/{crop_aud['n_defect_with_mask']}",
            flush=True,
        )

    # 2. Fit exact two-pass float64 PCA spectra on FULL build_paths for blocks (5..8) and (5..9)
    sp_sub_392 = fit_pca_spectrum(bf["sub_392"], device=device, ev_threshold=0.99)
    sp_sub_784 = fit_pca_spectrum(bf["sub_784"], device=device, ev_threshold=0.99)
    spectra_sub = [sp_sub_392, sp_sub_784]

    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device, ev_threshold=0.99)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device, ev_threshold=0.99)
    spectra_v2 = [sp_v2_392, sp_v2_784]

    print(
        f"    PCA k_top(tau=0.99): 392={sp_sub_392.k_top}/768 ({sp_sub_392.adaptive_side}), "
        f"784={sp_sub_784.k_top}/768 ({sp_sub_784.adaptive_side})",
        flush=True,
    )

    stage1_h1_h2_rows: list[dict] = []
    stage1_h4_rows: list[dict] = []
    stage1_v1_v2_rows: list[dict] = []
    stage2_v2_ablation_rows: list[dict] = []
    stage2_v3_ablation_rows: list[dict] = []
    stage2_visa_audit_rows: list[dict] = []
    saved_maps: dict[str, np.ndarray] = {}

    def _run_pure_codec(tag: str, group: str, cfg: SubspaceCodecConfig, *, save_map_key: str | None = None):
        enc = encode_class_bank(spectra_sub, cfg)
        loaded = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
        scores, maps = score_multiscale_bank(
            [tf["sub_392"], tf["sub_784"]], loaded, device,
            out_size=(224, 224), blur_ksize=cfg.blur_ksize, blur_sigma=cfg.blur_sigma,
        )
        m = evaluate_predictions(labels, masks_224, scores, maps, device, evaluator=ev224)
        if save_map_key is not None:
            saved_maps[save_map_key] = maps.detach().cpu().numpy().astype(np.float16)
        return _eval_and_pack_record(dataset, category, tag, group, cfg, enc, loaded, m), maps

    # =========================================================================
    # STAGE 1A — H1 (Full-rank tau=0.99) & H4 (4-Codec Shootout: FP16/INT8/Raw-INT4/DCT-INT4)
    # =========================================================================
    h1_specs = [
        ("top_fp16_full", "H1", SubspaceCodecConfig("top", "fp16"), "h1__top_fp16"),
        ("minor_fp16_full", "H1", SubspaceCodecConfig("minor", "fp16"), None),
        ("adaptive_fp16_full", "H1", SubspaceCodecConfig("adaptive", "fp16"), "h1__adaptive_fp16"),
        ("top_int8_full", "H1", SubspaceCodecConfig("top", "int8"), "h1__top_int8"),
        ("minor_int8_full", "H1", SubspaceCodecConfig("minor", "int8"), None),
        ("adaptive_int8_full", "H1", SubspaceCodecConfig("adaptive", "int8"), "h1__adaptive_int8"),
    ]
    for tag, grp, cfg, mkey in h1_specs:
        rec, _ = _run_pure_codec(tag, grp, cfg, save_map_key=mkey)
        stage1_h1_h2_rows.append(rec)
        if tag in ("top_fp16_full", "adaptive_fp16_full", "adaptive_int8_full"):
            stage1_h4_rows.append(dict(rec, group="H4_full"))

    # H4 new codecs (INT4 Raw vs 2D-DCT INT4) at full-rank (<= 288 KiB basis!)
    for tag, side, codec, mkey in [
        ("top_int4_raw_full", "top", "int4_raw", None),
        ("top_int4_dct_full", "top", "int4_dct", "h4__top_int4_dct_full"),
        ("adaptive_int4_raw_full", "adaptive", "int4_raw", "h4__adaptive_int4_raw_full"),
        ("adaptive_int4_dct_full", "adaptive", "int4_dct", "h4__adaptive_int4_dct_full"),
    ]:
        cfg = SubspaceCodecConfig(side, codec)
        rec, _ = _run_pure_codec(tag, "H4_full", cfg, save_map_key=mkey)
        stage1_h4_rows.append(rec)

    # =========================================================================
    # STAGE 1B — H2 Hard Byte Caps (256 KiB primary -> 64 / 128 / 512 KiB) + H4 @ 128 KiB
    # =========================================================================
    for cap_kib in (256, 128, 64, 512):
        cap_b = cap_kib * 1024
        for side in ("top", "minor", "adaptive"):
            for codec in ("fp16", "int8"):
                mkey = f"h2_{cap_kib}__{side}_{codec}" if side in ("top", "adaptive") and codec == "int8" else None
                cfg = SubspaceCodecConfig(side, codec, budget_bytes=cap_b)
                rec, _ = _run_pure_codec(f"{side}_{codec}_{cap_kib}k", f"H2_{cap_kib}k", cfg, save_map_key=mkey)
                stage1_h1_h2_rows.append(rec)

        # Also evaluate INT4 raw & 2D-DCT-INT4 under every hard budget cap!
        for codec in ("int4_raw", "int4_dct"):
            mkey = f"h4_{cap_kib}__adaptive_{codec}" if cap_kib in (128, 256) else None
            cfg = SubspaceCodecConfig("adaptive", codec, budget_bytes=cap_b)
            rec, _ = _run_pure_codec(f"adaptive_{codec}_{cap_kib}k", f"H4_{cap_kib}k", cfg, save_map_key=mkey)
            stage1_h4_rows.append(rec)

        # Secondary ablations at 256 KiB & 128 KiB: minor-strided (v2-style) & rank-proportional r392:r784
        if cap_kib in (128, 256):
            cfg_strided = SubspaceCodecConfig("minor", "int8", minor_strategy="strided", budget_bytes=cap_b)
            rec_s, _ = _run_pure_codec(f"minor_strided_int8_{cap_kib}k", f"H2_{cap_kib}k_ablation", cfg_strided)
            stage1_h1_h2_rows.append(rec_s)

            for codec in ("int8", "int4_dct"):
                cfg_rp = SubspaceCodecConfig("adaptive", codec, budget_bytes=cap_b, allocation_mode="rank_proportional")
                rec_rp, _ = _run_pure_codec(
                    f"adaptive_{codec}_rankprop_{cap_kib}k", f"H2_{cap_kib}k_ablation", cfg_rp,
                    save_map_key=f"m4_{cap_kib}__adaptive_{codec}_rp" if codec == "int4_dct" else None,
                )
                stage1_h4_rows.append(rec_rp)

    # =========================================================================
    # STAGE 1C — Fixed sel_128 Audit: v1 (128 nested) vs v2 (128 nested) vs v2 (256 nested)
    # =========================================================================
    subs = nested_subsample_indices(len(build_paths), (256, 128), seed=0)
    idx_128 = torch.as_tensor(subs[128], dtype=torch.long)
    idx_256 = torch.as_tensor(subs[256], dtype=torch.long)
    cal_64 = torch.as_tensor(nested_subsample_indices(len(cal_paths), (64,), seed=0)[64], dtype=torch.long)

    sp_v1_128 = [
        fit_pca_spectrum(bf["v1_392"].index_select(0, idx_128), device=device),
        fit_pca_spectrum(bf["v1_784"].index_select(0, idx_128), device=device),
    ]
    sp_v2_128 = [
        fit_pca_spectrum(bf["v2_392"].index_select(0, idx_128), device=device),
        fit_pca_spectrum(bf["v2_784"].index_select(0, idx_128), device=device),
    ]
    sp_v2_256 = [
        fit_pca_spectrum(bf["v2_392"].index_select(0, idx_256), device=device),
        fit_pca_spectrum(bf["v2_784"].index_select(0, idx_256), device=device),
    ]
    cfg_v12_minor = SubspaceCodecConfig("minor", "int8", minor_strategy="strided", budget_bytes=450 * 1024)

    v1_res = run_v3_system_ablation_variant(
        sp_v1_128,
        [bf["v1_392"].index_select(0, idx_128), bf["v1_784"].index_select(0, idx_128)],
        [cf["v1_392"].index_select(0, cal_64), cf["v1_784"].index_select(0, cal_64)],
        [tf["v1_392"], tf["v1_784"]],
        cfg_v12_minor, device,
        alpha=0.25, use_context=True, use_blur=False, global_mode="deep_only",
        build_gd=bf["gd_v1"].index_select(0, idx_128), cal_gd=cf["gd_v1"].index_select(0, cal_64), test_gd=tf["gd_v1"],
        subtract_head_from_budget=True,
    )
    m_v1 = evaluate_predictions(labels, masks_224, v1_res["scores"], v1_res["maps"], device, evaluator=ev224)
    stage1_v1_v2_rows.append(dict(
        dataset=dataset, category=category, variant="v1_nested128_fixed", n_build=len(idx_128),
        raw_kib=v1_res["raw_bytes"] / 1024.0, aupro_05_pct=100 * m_v1["aupro_05"],
        small_aupro_05_pct=100 * m_v1["small_aupro_05"], pixel_ap_pct=100 * m_v1["pixel_ap"],
        image_auroc_pct=100 * m_v1["image_auroc"],
    ))

    for vname, sp_cur, idx_cur in [("v2_nested128_fixed", sp_v2_128, idx_128), ("v2_nested256_fixed", sp_v2_256, idx_256)]:
        r = run_v3_system_ablation_variant(
            sp_cur,
            [bf["v2_392"].index_select(0, idx_cur), bf["v2_784"].index_select(0, idx_cur)],
            [cf["v2_392"].index_select(0, cal_64), cf["v2_784"].index_select(0, cal_64)],
            [tf["v2_392"], tf["v2_784"]],
            cfg_v12_minor, device,
            alpha=0.16, use_context=True, use_blur=True, blur_sigma=2.0, global_mode="deep_early",
            build_gd=bf["gd_v2"].index_select(0, idx_cur), cal_gd=cf["gd_v2"].index_select(0, cal_64), test_gd=tf["gd_v2"],
            build_early=bf["early_desc"].index_select(0, idx_cur), cal_early=cf["early_desc"].index_select(0, cal_64), test_early=tf["early_desc"],
            subtract_head_from_budget=True,
        )
        mv = evaluate_predictions(labels, masks_224, r["scores"], r["maps"], device, evaluator=ev224)
        stage1_v1_v2_rows.append(dict(
            dataset=dataset, category=category, variant=vname, n_build=len(idx_cur),
            raw_kib=r["raw_bytes"] / 1024.0, aupro_05_pct=100 * mv["aupro_05"],
            small_aupro_05_pct=100 * mv["small_aupro_05"], pixel_ap_pct=100 * mv["pixel_ap"],
            image_auroc_pct=100 * mv["image_auroc"],
        ))
        if vname == "v2_nested256_fixed":
            saved_maps["v2_256"] = r["maps"].detach().cpu().numpy().astype(np.float16)

    # =========================================================================
    # STAGE 2A — Full 2x2 Ablation for Legacy v2 (blocks 5..9, minor-int8)
    # =========================================================================
    for alpha_v in (0.0, 0.16):
        for ctx_v in (False, True):
            r = run_v3_system_ablation_variant(
                spectra_v2, [bf["v2_392"], bf["v2_784"]], [cf["v2_392"], cf["v2_784"]], [tf["v2_392"], tf["v2_784"]],
                cfg_v12_minor, device, alpha=alpha_v, use_context=ctx_v, use_blur=True, blur_sigma=2.0,
                global_mode="none", subtract_head_from_budget=True,
            )
            mv = evaluate_predictions(labels, masks_224, r["scores"], r["maps"], device, evaluator=ev224)
            stage2_v2_ablation_rows.append(dict(
                dataset=dataset, category=category, variant=f"v2_alpha{alpha_v}_ctx{int(ctx_v)}",
                alpha=alpha_v, use_context=int(ctx_v), use_blur=1, global_mode="none",
                raw_kib=r["raw_bytes"] / 1024.0, head_kib=r["head_bytes"] / 1024.0,
                aupro_05_pct=100 * mv["aupro_05"], pixel_ap_pct=100 * mv["pixel_ap"],
                image_auroc_pct=100 * mv["image_auroc"],
            ))
    for vtag, blur_v, gmode in [("v2_noblur", False, "none"), ("v2_global_deep", True, "deep_only"), ("v2_global_full", True, "deep_early")]:
        r = run_v3_system_ablation_variant(
            spectra_v2, [bf["v2_392"], bf["v2_784"]], [cf["v2_392"], cf["v2_784"]], [tf["v2_392"], tf["v2_784"]],
            cfg_v12_minor, device, alpha=0.16, use_context=True, use_blur=blur_v, blur_sigma=2.0,
            global_mode=gmode, build_gd=bf["gd_v2"], cal_gd=cf["gd_v2"], test_gd=tf["gd_v2"],
            build_early=bf["early_desc"], cal_early=cf["early_desc"], test_early=tf["early_desc"],
            subtract_head_from_budget=True,
        )
        mv = evaluate_predictions(labels, masks_224, r["scores"], r["maps"], device, evaluator=ev224)
        stage2_v2_ablation_rows.append(dict(
            dataset=dataset, category=category, variant=vtag,
            alpha=0.16, use_context=1, use_blur=int(blur_v), global_mode=gmode,
            raw_kib=r["raw_bytes"] / 1024.0, head_kib=r["head_bytes"] / 1024.0,
            aupro_05_pct=100 * mv["aupro_05"], pixel_ap_pct=100 * mv["pixel_ap"],
            image_auroc_pct=100 * mv["image_auroc"],
        ))

    # =========================================================================
    # STAGE 2B — Full Ablation M5 on Proposed Model v3 (adaptive 2D-DCT INT4 + QR, full-rank <= 300 KiB)
    # =========================================================================
    cfg_v3_core = SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=None)
    m5_grid = [
        ("M5_core_raw_nocal_noctx_blur", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], None, False, True, "none", "5..8"),
        ("M5_core_raw_nocal_noctx_noblur", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], None, False, False, "none", "5..8"),
        ("M5_alpha0.0_ctx0", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], 0.0, False, True, "none", "5..8"),
        ("M5_alpha0.0_ctx1", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], 0.0, True, True, "none", "5..8"),
        ("M5_alpha0.16_ctx0", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], 0.16, False, True, "none", "5..8"),
        ("M5_alpha0.16_ctx1", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], 0.16, True, True, "none", "5..8"),
        ("M5_core_global_deep", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], None, False, True, "deep_only", "5..8"),
        ("M5_core_global_deep_early", spectra_sub, [bf["sub_392"], bf["sub_784"]], [cf["sub_392"], cf["sub_784"]], [tf["sub_392"], tf["sub_784"]], bf["gd_sub"], cf["gd_sub"], tf["gd_sub"], None, False, True, "deep_early", "5..8"),
        ("M5_blocks5to9_core", spectra_v2, [bf["v2_392"], bf["v2_784"]], [cf["v2_392"], cf["v2_784"]], [tf["v2_392"], tf["v2_784"]], bf["gd_v2"], cf["gd_v2"], tf["gd_v2"], None, False, True, "none", "5..9"),
        ("M5_blocks5to9_alpha0.0_ctx0", spectra_v2, [bf["v2_392"], bf["v2_784"]], [cf["v2_392"], cf["v2_784"]], [tf["v2_392"], tf["v2_784"]], bf["gd_v2"], cf["gd_v2"], tf["gd_v2"], 0.0, False, True, "none", "5..9"),
    ]
    for vtag, sps, bts, cts, tts, bgd, cgd, tgd, al, uctx, ublur, gmode, blks in m5_grid:
        r = run_v3_system_ablation_variant(
            sps, bts, cts, tts, cfg_v3_core, device,
            alpha=al, use_context=uctx, use_blur=ublur, blur_sigma=4.0,
            global_mode=gmode, build_gd=bgd, cal_gd=cgd, test_gd=tgd,
            build_early=bf["early_desc"], cal_early=cf["early_desc"], test_early=tf["early_desc"],
            subtract_head_from_budget=False,
        )
        mv = evaluate_predictions(labels, masks_224, r["scores"], r["maps"], device, evaluator=ev224)
        stage2_v3_ablation_rows.append(dict(
            dataset=dataset, category=category, variant=vtag, blocks=blks,
            alpha=(-1.0 if al is None else al), use_context=int(uctx), use_blur=int(ublur), global_mode=gmode,
            raw_kib=r["raw_bytes"] / 1024.0, basis_kib=r["basis_only_bytes"] / 1024.0, head_kib=r["head_bytes"] / 1024.0,
            aupro_05_pct=100 * mv["aupro_05"], aupro_30_pct=100 * mv["aupro_30"],
            pixel_ap_pct=100 * mv["pixel_ap"], image_auroc_pct=100 * mv["image_auroc"],
        ))

    # =========================================================================
    # STAGE 2C — VisA High-Res 512x512 Small-Defect Audit (min_area in {0, 4, 16}, Q25 vs <0.5% orig mask)
    # =========================================================================
    if dataset == "visa":
        split_512 = load_locked_manifest_split(manifest_path, raw_root, mask_size=(512, 512))
        masks_512 = split_512["masks"]
        orig_fracs = _compute_orig_mask_area_fracs_512(split_512["orig_mask_paths"], masks_512)
        audit_models = {
            "top_fp16_full": saved_maps["h1__top_fp16"],
            "top_int8_full": saved_maps["h1__top_int8"],
            "adaptive_int8_full": saved_maps["h1__adaptive_int8"],
            "adaptive_dct_int4_full": saved_maps["h4__adaptive_int4_dct_full"],
            "v2_256": saved_maps["v2_256"],
        }
        for min_area in (0, 4, 16):
            ev512 = ExtendedLocalization(
                masks_512, min_small_area=min_area, small_area_frac=0.005, region_area_frac_override=orig_fracs
            ).on_device(device)
            for mname, m224_np in audit_models.items():
                mt = torch.as_tensor(m224_np, device=device, dtype=torch.float32)
                m512_t = F.interpolate(mt.unsqueeze(1), size=(512, 512), mode="bilinear", align_corners=False).squeeze(1)
                loc = ev512.evaluate_device(m512_t, include_pixel_metrics=False)
                stage2_visa_audit_rows.append(dict(
                    dataset=dataset, category=category, model=mname, min_small_area=min_area,
                    regions=loc["regions"], eligible_regions=loc["eligible_regions"],
                    small_q25_regions=loc["small_regions"], small_frac_regions=loc["small_frac_regions"],
                    aupro_05_pct=100 * loc["aupro_05"],
                    small_q25_aupro_05_pct=(100 * loc["small_aupro_05"]) if loc["small_aupro_05"] is not None else None,
                    small_frac05_aupro_05_pct=(100 * loc["small_frac_aupro_05"]) if loc["small_frac_aupro_05"] is not None else None,
                ))

    # Persist compact float16 anomaly maps locally for paired image-cluster bootstrap
    maps_cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        maps_npz_path,
        masks=masks_224,
        labels=labels.astype(np.int64),
        valid_loc=valid_loc.astype(bool),
        mask_geometry=np.asarray(expected_mask_geometry(dataset)),
        **saved_maps,
    )

    result = {
        "dataset": dataset,
        "category": category,
        "preprocessing": pp,
        "mask_crop_audit": crop_aud,
        "extract_sec": extract_sec,
        "total_sec": perf_counter() - t0,
        "k_top_392": sp_sub_392.k_top,
        "k_top_784": sp_sub_784.k_top,
        "stage1_h1_h2": stage1_h1_h2_rows,
        "stage1_h4": stage1_h4_rows,
        "stage1_v1_v2": stage1_v1_v2_rows,
        "stage2_v2_ablation": stage2_v2_ablation_rows,
        "stage2_v3_ablation": stage2_v3_ablation_rows,
        "stage2_visa_audit": stage2_visa_audit_rows,
    }
    ckpt.save(unit_id, key_spec, result)
    print(f"    [SAVED & VERIFIED] {dataset}/{category} in {result['total_sec']:.1f}s", flush=True)

    del bf, cf, tf, saved_maps, ev224
    gc.collect()
    shutil.rmtree(tmp_mm_root, ignore_errors=True)
    torch.cuda.empty_cache()
    return result


def _summarize_bootstrap_pair(
    pair_name: str,
    key_a: str,
    key_b: str,
    maps_cache_dir: Path,
    n_resamples: int = 10_000,
) -> dict:
    ds_boots = {}
    for ds in ("mvtec_ad", "visa"):
        items = []
        for cat in DATASET_SOURCES[ds]["categories"]:
            npz_p = maps_cache_dir / f"{ds}__{cat}_maps.npz"
            with np.load(npz_p, allow_pickle=False) as z:
                validate_npz_mask_geometry(z, ds, npz_p)
                item = {
                    "category": cat,
                    "masks": z["masks"].astype(bool),
                    "maps_a": z[key_a].astype(np.float32),
                    "maps_b": z[key_b].astype(np.float32),
                }
                if "valid_loc" in z:
                    item["valid_loc"] = z["valid_loc"].astype(bool)
                elif "labels" in z:
                    item["labels"] = z["labels"].astype(np.int64)
                items.append(item)
        ds_boots[ds] = paired_image_bootstrap(items, n_resamples=n_resamples, fpr_cap=0.05, seed=0)

    # Dev macro = equal average of MVTec AD and VisA macro replicates
    dev_samples = 0.5 * (ds_boots["mvtec_ad"]["macro_samples_pp"] + ds_boots["visa"]["macro_samples_pp"])
    dev_low = float(np.percentile(dev_samples, 2.5))
    dev_high = float(np.percentile(dev_samples, 97.5))
    dev_mean = float(np.mean(dev_samples))

    if dev_low > 0.50:
        verdict = "WIN (> +0.50 pp)"
    elif dev_high < -0.50:
        verdict = "LOSS (< -0.50 pp)"
    elif dev_low >= -0.50 and dev_high <= 0.50:
        verdict = "EQUIVALENT (within +-0.50 pp)"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "pair": pair_name,
        "key_a": key_a,
        "key_b": key_b,
        "dev_delta_pp": dev_mean,
        "dev_ci95_low_pp": dev_low,
        "dev_ci95_high_pp": dev_high,
        "verdict_050pp": verdict,
        "mvtec_delta_pp": ds_boots["mvtec_ad"]["macro_delta_mean_pp"],
        "mvtec_ci95": [ds_boots["mvtec_ad"]["macro_ci95_low_pp"], ds_boots["mvtec_ad"]["macro_ci95_high_pp"]],
        "visa_delta_pp": ds_boots["visa"]["macro_delta_mean_pp"],
        "visa_ci95": [ds_boots["visa"]["macro_ci95_low_pp"], ds_boots["visa"]["macro_ci95_high_pp"]],
    }


def generate_figures_and_report(
    all_results: list[dict],
    drive_out: Path,
    maps_cache_dir: Path,
    n_bootstrap: int = 10_000,
) -> None:
    h1_h2 = [r for res in all_results for r in res["stage1_h1_h2"]]
    h4 = [r for res in all_results for r in res["stage1_h4"]]
    v1_v2 = [r for res in all_results for r in res["stage1_v1_v2"]]
    v2_ab = [r for res in all_results for r in res["stage2_v2_ablation"]]
    v3_ab = [r for res in all_results for r in res["stage2_v3_ablation"]]
    visa_aud = [r for res in all_results for r in res["stage2_visa_audit"]]

    write_csv(drive_out / "stage1_h1_h2.csv", h1_h2)
    write_csv(drive_out / "stage1_h4_codecs.csv", h4)
    write_csv(drive_out / "stage1_v1_v2_fixed.csv", v1_v2)
    write_csv(drive_out / "stage2_v2_ablation.csv", v2_ab)
    write_csv(drive_out / "stage2_v3_ablation_M0_M5.csv", v3_ab)
    write_csv(drive_out / "stage2_visa_small_audit.csv", visa_aud)

    # Run 10,000 paired image-cluster bootstrap verdicts
    print(f"\n=== Running {n_bootstrap:,} Paired Image-Cluster Bootstrap Verdicts ===", flush=True)
    pairs = [
        ("H1_adaptive_int8_vs_top_int8_full", "h1__adaptive_int8", "h1__top_int8"),
        ("H1_adaptive_int8_vs_top_fp16_full", "h1__adaptive_int8", "h1__top_fp16"),
        ("H4_dct_int4_vs_top_fp16_full", "h4__adaptive_int4_dct_full", "h1__top_fp16"),
        ("H4_dct_int4_vs_raw_int4_full", "h4__adaptive_int4_dct_full", "h4__adaptive_int4_raw_full"),
        ("H4_dct_int4_vs_adaptive_int8_full", "h4__adaptive_int4_dct_full", "h1__adaptive_int8"),
        ("H2_256k_adaptive_int8_vs_top_int8", "h2_256__adaptive_int8", "h2_256__top_int8"),
        ("H4_128k_dct_int4_vs_top_int8", "h4_128__adaptive_int4_dct", "h2_128__top_int8"),
        ("H4_128k_dct_int4_vs_raw_int4", "h4_128__adaptive_int4_dct", "h4_128__adaptive_int4_raw"),
        ("H4_256k_dct_int4_vs_top_int8", "h4_256__adaptive_int4_dct", "h2_256__top_int8"),
        ("H2_64k_adaptive_int8_vs_top_int8", "h2_64__adaptive_int8", "h2_64__top_int8"),
        ("H2_512k_adaptive_int8_vs_top_int8", "h2_512__adaptive_int8", "h2_512__top_int8"),
    ]
    verdicts = [_summarize_bootstrap_pair(name, ka, kb, maps_cache_dir, n_resamples=n_bootstrap) for name, ka, kb in pairs]
    (drive_out / "stage1_bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2) + "\n", encoding="utf-8")

    # Plot Figure 1: Rate-Distortion Curve (64 -> 512 KiB) side-by-side MVTec AD & VisA
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    all_rows = h1_h2 + h4
    curves = [
        ("top-FP16", "top", "fp16", "--o", "#7f8c8d"),
        ("top-INT8", "top", "int8", "-s", "#e67e22"),
        ("adaptive-INT8 (B+)", "adaptive", "int8", "-^", "#2980b9"),
        ("adaptive-Raw-INT4", "adaptive", "int4_raw", ":d", "#8e44ad"),
        ("adaptive-2D-DCT-INT4 (v3)", "adaptive", "int4_dct", "-*", "#27ae60"),
    ]
    for ax, ds, title in zip(axes, ("mvtec_ad", "visa"), ("MVTec AD (15 classes)", "VisA (12 classes)")):
        for label, side, codec, style, color in curves:
            xs, ys = [], []
            for cap in (64, 128, 256, 512):
                sub = [
                    r for r in all_rows
                    if r["dataset"] == ds and r["side_mode"] == side and r["codec"] == codec
                    and r["budget_kib"] == cap and r["allocation_mode"] == "equal" and r["minor_strategy"] == "contiguous"
                ]
                if sub:
                    xs.append(np.mean([r["raw_kib"] for r in sub]))
                    ys.append(np.mean([r["aupro_05_pct"] for r in sub]))
            if xs:
                ax.plot(xs, ys, style, label=label, color=color, linewidth=2.0, markersize=6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Raw Uncompressed Bank Size (KiB / class)")
        ax.set_ylabel("All-Region AUPRO@0.05 (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(drive_out / "fig1_rate_distortion.png")
    plt.close(fig)

    # Plot Figure: Principal Angle Error sin(theta_max) across Codecs
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    codec_tags = [
        ("FP16+QR", "adaptive_fp16_full"),
        ("INT8+QR", "adaptive_int8_full"),
        ("Raw INT4+QR", "adaptive_int4_raw_full"),
        ("2D-DCT INT4+QR (v3)", "adaptive_int4_dct_full"),
    ]
    vals = []
    labels_x = []
    for lbl, tg in codec_tags:
        sub = [r["sin_theta_max"] for r in h4 if r["tag"] == tg and r["sin_theta_max"] is not None]
        if sub:
            vals.append(sub)
            labels_x.append(lbl)
    if vals:
        ax2.boxplot(vals, tick_labels=labels_x, showmeans=True)
        ax2.set_ylabel("Max Principal Angle Error  sin(theta_max)")
        ax2.set_title("Subspace Projection Distortion Across 27 Classes (MVTec + VisA)")
        ax2.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(drive_out / "fig_codec_angle_error.png")
    plt.close(fig2)

    # Build concise Markdown Scientific Checkpoint Report
    def _macro_mean(rows: list[dict], key: str, val_col: str, key_col: str = "tag") -> tuple[float, float, float]:
        mv = [r[val_col] for r in rows if r["dataset"] == "mvtec_ad" and r[key_col] == key and r[val_col] is not None]
        vi = [r[val_col] for r in rows if r["dataset"] == "visa" and r[key_col] == key and r[val_col] is not None]
        m_mv = float(np.mean(mv)) if mv else float("nan")
        m_vi = float(np.mean(vi)) if vi else float("nan")
        return m_mv, m_vi, 0.5 * (m_mv + m_vi)

    lines = [
        "# STAGE 1 & STAGE 2 — SCIENTIFIC CHECKPOINT REPORT (Dev: MVTec AD 15 + VisA 12)",
        "",
        "## 1. H1 & H4 Full-Rank Codec Shootout (tau=0.99, Same Features blocks 5..8)",
        "| Variant | Raw KiB (MVTec / VisA) | Basis KiB Max | sin(theta_max) | MVTec AUPRO@5 | VisA AUPRO@5 | Dev Macro |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tg in ("top_fp16_full", "top_int8_full", "adaptive_int8_full", "adaptive_int4_raw_full", "adaptive_int4_dct_full"):
        src = h4 if "int4" in tg else h1_h2
        k_mv, k_vi, _ = _macro_mean(src, tg, "raw_kib")
        b_max = max([r["basis_kib"] for r in src if r["tag"] == tg] or [0.0])
        _, _, ang = _macro_mean(src, tg, "sin_theta_max")
        a_mv, a_vi, a_dev = _macro_mean(src, tg, "aupro_05_pct")
        lines.append(f"| `{tg}` | {k_mv:.1f} / {k_vi:.1f} | {b_max:.1f} | {ang:.4f} | {a_mv:.2f}% | {a_vi:.2f}% | **{a_dev:.2f}%** |")

    # Check H1 raw byte savings
    top8_bytes = sum(r["raw_bytes"] for r in h1_h2 if r["tag"] == "top_int8_full")
    adp8_bytes = sum(r["raw_bytes"] for r in h1_h2 if r["tag"] == "adaptive_int8_full")
    dct4_bytes = sum(r["raw_bytes"] for r in h4 if r["tag"] == "adaptive_int4_dct_full")
    fp16_bytes = sum(r["raw_bytes"] for r in h1_h2 if r["tag"] == "top_fp16_full")
    h1_saving_pct = 100.0 * (1.0 - adp8_bytes / max(top8_bytes, 1))
    h4_saving_vs_fp16 = 100.0 * (1.0 - dct4_bytes / max(fp16_bytes, 1))
    h4_saving_vs_top8 = 100.0 * (1.0 - dct4_bytes / max(top8_bytes, 1))
    lines.extend([
        "",
        f"- **H1 Raw Byte Reduction (`adaptive-INT8` vs `top-INT8`):** `{h1_saving_pct:.2f}%` (Gate >= 10%: **{'PASS' if h1_saving_pct >= 10.0 else 'FAIL'}**)",
        f"- **H4 Raw Byte Reduction (`v3 DCT-INT4` vs `top-FP16` / `top-INT8`):** `{h4_saving_vs_fp16:.2f}%` vs FP16 | `{h4_saving_vs_top8:.2f}%` vs `top-INT8`",
        "",
        "## 2. Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin +-0.50 pp)",
        "| Comparison | Dev Delta (pp) | 95% CI (pp) | MVTec Delta | VisA Delta | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for v in verdicts:
        lines.append(
            f"| `{v['pair']}` | {v['dev_delta_pp']:+.3f} | [{v['dev_ci95_low_pp']:+.3f}, {v['dev_ci95_high_pp']:+.3f}] "
            f"| {v['mvtec_delta_pp']:+.3f} | {v['visa_delta_pp']:+.3f} | **{v['verdict_050pp']}** |"
        )

    lines.extend([
        "",
        "## 3. Stage 2 Full Ablation M5 on v3 (2D-DCT-INT4 + QR)",
        "| M5 Variant | Blocks | Raw KiB | MVTec AUPRO@5 | VisA AUPRO@5 | Dev Macro | Dev I-AUROC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    seen_m5 = list(dict.fromkeys(r["variant"] for r in v3_ab))
    for vt in seen_m5:
        blks = next(r["blocks"] for r in v3_ab if r["variant"] == vt)
        _, _, rk = _macro_mean(v3_ab, vt, "raw_kib", key_col="variant")
        a_mv, a_vi, a_dev = _macro_mean(v3_ab, vt, "aupro_05_pct", key_col="variant")
        _, _, i_dev = _macro_mean(v3_ab, vt, "image_auroc_pct", key_col="variant")
        lines.append(f"| `{vt}` | `{blks}` | {rk:.1f} | {a_mv:.2f}% | {a_vi:.2f}% | **{a_dev:.2f}%** | {i_dev:.2f}% |")

    report_text = "\n".join(lines) + "\n"
    (drive_out / "STAGE2_CHECKPOINT_REPORT.md").write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--maps-cache", type=Path, default=None)
    ap.add_argument("--bootstrap", type=int, default=10_000)
    args = ap.parse_args()
    maps_cache = args.maps_cache if args.maps_cache is not None else (args.drive_out / "maps_cache")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = load_dinov2_encoder("b14", device, max_block=9)
    ckpt = AtomicDriveCheckpoint(args.drive_out / "checkpoints")

    all_results = []
    for ds in ("mvtec_ad", "visa"):
        raw_root = args.datasets_dir / ds
        for cat in DATASET_SOURCES[ds]["categories"]:
            mpath = args.manifests_dir / ds / f"{cat}.json"
            res = process_category(ds, cat, raw_root, mpath, encoder, device, maps_cache, ckpt)
            all_results.append(res)

    generate_figures_and_report(all_results, args.drive_out, maps_cache, n_bootstrap=args.bootstrap)
    print("\n=== SCIENTIFIC CHECKPOINT REACHED (Stage 1 + Stage 2 COMPLETE) ===", flush=True)
    print(f"Review {args.drive_out / 'STAGE2_CHECKPOINT_REPORT.md'} before unlocking Stage 3 & Stage 4!", flush=True)


if __name__ == "__main__":
    main()
