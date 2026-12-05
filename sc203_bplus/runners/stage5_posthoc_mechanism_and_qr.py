"""Stage 5 (Strictly Post-Hoc): MVTec AD 2 Mechanism Audit (Figure 2), Load-Time QR Ablation, & Fidelity CIs.

SCIENTIFIC INTEGRITY NOTE:
  This script is strictly POST-HOC diagnostic & ablation analysis executed AFTER Stage 4 Blind was locked
  and scored. It NEVER modifies any locked Stage 1–4 CSV, manifest, or MVTec AD 2 private TIFF archive.

Produces:
  1. `posthoc_fidelity_bootstrap_256k.json`: Paired 10,000-resample bootstrap CIs for
     `(B+@256 - top_fp16_full)` and `(top8@256 - top_fp16_full)` across Dev & Holdout caches (0s GPU).
  2. `posthoc_ad2_mechanism.csv` + `posthoc_ad2_pr_bins.csv` + `fig2_ad2_mechanism.png`:
     Exact FP32 band decomposition (`s_0`, `s_T = s_0 + Delta_top`, `s_M = s_0 - Delta_minor`) at exact
     256 KiB ranks on all 8 MVTec AD 2 `test_public` classes (fused 0.4/0.6 + per-scale 392 & 784),
     overlaid with real INT8+QR codecs, computing Codex's 3 exact quantities:
       (i)   Region-size stratified AUPRO@0.05 (using same per-method FPR thresholds; weighted sum == AUPRO_all)
       (ii)  Integrated Pixel Recall over the exact same FPR in [0, 0.05] domain
       (iii) Exact 10-bin Recall-decomposed Pixel AP (sum of bins == exact Pixel AP) + recall@FPR=5%
  3. `posthoc_qr_ablation.csv`: Load-time QR ablation (`use_qr=True vs False`) for
     `{top_int8, adaptive_int8, adaptive_int4_raw, adaptive_int4_dct}` at `full / 256k / 64k` on
     MVTec AD 2 (zero extra extraction) and optionally Dev MVTec AD + VisA (`--qr-dev`).
  4. `POSTHOC_MECHANISM_AND_QR_REPORT.md`: Complete diagnostic summary table.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    IMG_EXTS,
    _find_category_dir,
    load_locked_manifest_split,
    load_mvtec_ad2_split,
    validate_npz_mask_geometry,
)
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    score_multiscale_bank,
)

# Mutually exclusive physical original-mask area-fraction bins (summing to 100% of regions)
AREA_BINS: tuple[tuple[str, float, float], ...] = (
    ("small_lt02pct", 0.0, 0.002),
    ("med_02_10pct", 0.002, 0.010),
    ("large_ge10pct", 0.010, 1.01),
)


def _write_csv(path: Path, rows: list[dict]) -> None:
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


def _integrate_curve_at_cap(fpr: np.ndarray, y: np.ndarray, cap: float = 0.05) -> tuple[float, float]:
    """Exact trapezoid integration of y(fpr) on [0, cap] normalized by cap, plus endpoint y(cap)."""
    idx = int(np.searchsorted(fpr, cap, side="right")) - 1
    idx = max(0, min(idx, len(fpr) - 1))
    area = float(np.sum((fpr[1 : idx + 1] - fpr[:idx]) * (y[1 : idx + 1] + y[:idx]) * 0.5))
    width = cap - float(fpr[idx])
    end_y = float(y[idx])
    if width > 0.0 and idx + 1 < len(fpr) and fpr[idx + 1] > fpr[idx]:
        end_y = float(y[idx] + (y[idx + 1] - y[idx]) * (width / (fpr[idx + 1] - fpr[idx])))
        area += float(width * (y[idx] + end_y) * 0.5)
    elif width > 0.0:
        area += float(width * y[idx])
    return area / cap, end_y


def compute_ad2_orig_region_fracs(ad2_root: Path, category: str, masks_224: np.ndarray) -> np.ndarray:
    """Compute true original-resolution area fraction for each 8-connected region in masks_224."""
    cat_dir = _find_category_dir(ad2_root, category)
    pub_good = sorted(p for p in (cat_dir / "test_public" / "good").iterdir() if p.suffix.lower() in IMG_EXTS)
    pub_bad = sorted(p for p in (cat_dir / "test_public" / "bad").iterdir() if p.suffix.lower() in IMG_EXTS)
    gt_bad_dir = cat_dir / "test_public" / "ground_truth" / "bad"

    orig_paths: list[Path | None] = [None] * len(pub_good)
    for img_p in pub_bad:
        cand = gt_bad_dir / f"{img_p.stem}_mask.png"
        if not cand.exists():
            cand = gt_bad_dir / img_p.name
        orig_paths.append(cand if cand.exists() else None)

    fracs: list[float] = []
    h, w = masks_224.shape[-2:]
    for idx, m224 in enumerate(masks_224):
        if not m224.any():
            continue
        labeled, count = ndimage.label(m224, structure=np.ones((3, 3), dtype=bool))
        mp = orig_paths[idx] if idx < len(orig_paths) else None
        if mp is not None and mp.exists():
            with Image.open(mp) as im:
                orig_arr = (np.asarray(im.convert("L")) > 0).astype(np.float32)
            # Exact area-averaging via PIL.Image.BOX preserves exact original fg area per cell
            box_map = np.asarray(Image.fromarray(orig_arr, mode="F").resize((w, h), Image.Resampling.BOX), dtype=np.float64)
            orig_total_frac = float(orig_arr.mean())
            m224_total_frac = max(float(m224.mean()), 1e-12)
            for rid in range(1, count + 1):
                rmask = labeled == rid
                f_box = float(box_map[rmask].sum()) / float(h * w)
                if f_box <= 0.0:
                    f_box = float(rmask.mean()) * (orig_total_frac / m224_total_frac)
                fracs.append(min(1.0, max(0.0, f_box)))
        else:
            for rid in range(1, count + 1):
                fracs.append(float((labeled == rid).mean()))
    return np.asarray(fracs, dtype=np.float64)


def evaluate_mechanism_decomposition(
    masks: np.ndarray,
    maps: np.ndarray | torch.Tensor,
    *,
    orig_region_fracs: np.ndarray | None = None,
    fpr_cap: float = 0.05,
    n_recall_bins: int = 10,
) -> dict:
    """Compute Codex's 3 exact diagnostic quantities on a single continuous score map tensor.

    Guaranteed mathematical identities (verified in unit tests):
      1. Weighted average of bin AUPRO@fpr_cap == exact ExtendedLocalization AUPRO@fpr_cap (< 1e-6).
      2. Sum of recall-bin Pixel AP contributions == exact pixel_auroc_and_ap_device AP (< 1e-6).
      3. Integrated Pixel Recall uses the EXACT same sorted FPR curve as AUPRO@fpr_cap.
    """
    masks_b = np.asarray(masks, dtype=bool)
    maps_f = (
        maps.detach().cpu().numpy() if isinstance(maps, torch.Tensor) else np.asarray(maps)
    ).astype(np.float64)
    if maps_f.ndim == 4 and maps_f.shape[1] == 1:
        maps_f = maps_f[:, 0]
    if masks_b.shape != maps_f.shape:
        raise ValueError(f"Shape mismatch: masks {masks_b.shape} vs maps {maps_f.shape}")

    # Label 8-connected regions identically to ExtendedLocalization
    region_ids = np.zeros(masks_b.shape, dtype=np.int32)
    offset = 0
    for i in range(masks_b.shape[0]):
        if not masks_b[i].any():
            continue
        reg, cnt = ndimage.label(masks_b[i], structure=np.ones((3, 3), dtype=bool))
        region_ids[i] = np.where(reg > 0, reg + offset, 0)
        offset += cnt
    if offset < 1:
        raise ValueError("No foreground regions found")

    flat_ids = region_ids.ravel()
    flat_scores = maps_f.ravel()
    area = np.bincount(flat_ids, minlength=offset + 1).astype(np.float64)
    total_neg = float(area[0])
    total_pos = float(area[1:].sum())
    if total_neg <= 0 or total_pos <= 0:
        raise ValueError("Need both background and foreground pixels")

    if orig_region_fracs is None:
        img_pix = float(masks_b.shape[-2] * masks_b.shape[-1])
        reg_fracs = area[1:] / img_pix
    else:
        reg_fracs = np.asarray(orig_region_fracs, dtype=np.float64)
        if len(reg_fracs) != offset:
            raise ValueError(f"Region count mismatch: {len(reg_fracs)} vs {offset}")

    # Assign each region to exactly one area bin
    bin_masks: dict[str, np.ndarray] = {}
    for bname, lo, hi in AREA_BINS:
        bin_masks[bname] = (reg_fracs >= lo) & (reg_fracs < hi)

    # Exact tied-score sort descending
    order = np.argsort(-flat_scores, kind="stable")
    s_sorted = flat_scores[order]
    id_sorted = flat_ids[order]
    ends = np.r_[np.flatnonzero(s_sorted[1:] != s_sorted[:-1]), len(s_sorted) - 1]

    is_bg = id_sorted == 0
    is_fg = ~is_bg
    fp = np.cumsum(is_bg, dtype=np.float64)[ends]
    tp = np.cumsum(is_fg, dtype=np.float64)[ends]

    fpr = np.r_[0.0, fp / total_neg]
    pix_rec = np.r_[0.0, tp / total_pos]

    # Per-pixel normalized region weights for all + 3 mutually exclusive area bins
    inv_reg_area = np.zeros(offset + 1, dtype=np.float64)
    inv_reg_area[1:] = 1.0 / area[1:]
    w_all = inv_reg_area[id_sorted] / float(offset)
    pro_all = np.r_[0.0, np.cumsum(w_all, dtype=np.float64)[ends]]
    aupro_all, pro_at_cap = _integrate_curve_at_cap(fpr, pro_all, cap=fpr_cap)

    bin_aupros: dict[str, float | None] = {}
    bin_counts: dict[str, int] = {}
    for bname, _, _ in AREA_BINS:
        bm = bin_masks[bname]
        cnt_b = int(bm.sum())
        bin_counts[bname] = cnt_b
        if cnt_b == 0:
            bin_aupros[bname] = None
            continue
        inv_b = np.zeros(offset + 1, dtype=np.float64)
        inv_b[1:] = np.where(bm, 1.0 / area[1:], 0.0)
        w_b = inv_b[id_sorted] / float(cnt_b)
        pro_b = np.r_[0.0, np.cumsum(w_b, dtype=np.float64)[ends]]
        bin_aupros[bname], _ = _integrate_curve_at_cap(fpr, pro_b, cap=fpr_cap)

    # Quantity (2): Integrated Pixel Recall on exact same FPR in [0, fpr_cap]
    int_pix_rec, pix_rec_at_cap = _integrate_curve_at_cap(fpr, pix_rec, cap=fpr_cap)

    # Quantity (3): Exact Pixel AP decomposed into n_recall_bins equal recall intervals
    recall = tp / total_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    precision = tp / (ends.astype(np.float64) + 1.0)
    pixel_ap = float(np.sum((recall - recall_prev) * precision))

    edges = np.linspace(0.0, 1.0, n_recall_bins + 1)
    ap_bins = np.zeros(n_recall_bins, dtype=np.float64)
    for bi in range(n_recall_bins):
        lo_r, hi_r = edges[bi], edges[bi + 1]
        overlap_r = np.maximum(0.0, np.minimum(recall, hi_r) - np.maximum(recall_prev, lo_r))
        ap_bins[bi] = float(np.sum(overlap_r * precision))

    return {
        "aupro_05": aupro_all,
        "pro_at_05": pro_at_cap,
        "int_pixel_recall_05": int_pix_rec,
        "pixel_recall_at_05": pix_rec_at_cap,
        "pixel_ap": pixel_ap,
        "n_regions": offset,
        "bin_counts": bin_counts,
        "bin_aupro_05": bin_aupros,
        "ap_recall_bins": ap_bins.tolist(),
    }


def _fp32_band_map(
    tokens: torch.Tensor,
    sp: PCASpectrum,
    col_start: int,
    col_end: int,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute exact FP32 squared projection energy ||(x - mu) U[:, col_start:col_end]||^2, upsampled & blurred."""
    n_imgs, n_patches, dim = tokens.shape
    side_p = int(round(n_patches ** 0.5))
    mu = sp.mu.to(device=device, dtype=torch.float32)
    u_band = sp.evecs[:, col_start:col_end].to(device=device, dtype=torch.float32)
    if u_band.shape[1] == 0:
        return torch.zeros((n_imgs, out_size[0], out_size[1]), device=device, dtype=torch.float32)

    chunks = []
    for start in range(0, n_imgs, batch_size):
        x = tokens[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
        proj = (x - mu) @ u_band
        err = proj.square().sum(dim=-1).reshape(-1, side_p, side_p)
        up = F.interpolate(err.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        chunks.append(up)
    return torch.cat(chunks, dim=0)


def run_part1_fidelity_bootstrap(drive_out: Path, n_resamples: int = 10_000) -> list[dict]:
    """Post-hoc paired bootstrap CIs for (B+@256 - top_fp16_full) & (top8@256 - top_fp16_full) from existing caches."""
    print("\n=== [Part 1] Post-Hoc Fidelity Paired Bootstrap (0s GPU, existing map caches) ===", flush=True)
    out: list[dict] = []

    def _verdict(lo: float, hi: float) -> str:
        if lo > 0.50:
            return "WIN (> +0.50 pp)"
        if hi < -0.50:
            return "LOSS (< -0.50 pp)"
        if lo >= -0.50 and hi <= 0.50:
            return "EQUIVALENT (within +-0.50 pp)"
        return "INCONCLUSIVE"

    # Dev (MVTec + VisA) from maps_cache
    dev_dir = drive_out / "maps_cache"
    if dev_dir.is_dir():
        for cname, ka, kb in [
            ("posthoc_dev_Bplus256_vs_FP16full", "h2_256__adaptive_int8", "h1__top_fp16"),
            ("posthoc_dev_top8_256_vs_FP16full", "h2_256__top_int8", "h1__top_fp16"),
        ]:
            ds_boots = {}
            ok = True
            for ds in ("mvtec_ad", "visa"):
                items = []
                for cat in DATASET_SOURCES[ds]["categories"]:
                    p = dev_dir / f"{ds}__{cat}_maps.npz"
                    if not p.is_file():
                        ok = False
                        break
                    with np.load(p, allow_pickle=False) as z:
                        validate_npz_mask_geometry(z, ds, p)
                        if ka not in z or kb not in z:
                            ok = False
                            break
                        item = {"category": cat, "masks": z["masks"].astype(bool), "maps_a": z[ka].astype(np.float32), "maps_b": z[kb].astype(np.float32)}
                        if "valid_loc" in z:
                            item["valid_loc"] = z["valid_loc"].astype(bool)
                        elif "labels" in z:
                            item["labels"] = z["labels"].astype(np.int64)
                        items.append(item)
                if not ok:
                    break
                ds_boots[ds] = paired_image_bootstrap(items, n_resamples=n_resamples, fpr_cap=0.05, seed=0)
            if ok:
                dev_s = 0.5 * (ds_boots["mvtec_ad"]["macro_samples_pp"] + ds_boots["visa"]["macro_samples_pp"])
                lo, hi, mn = float(np.percentile(dev_s, 2.5)), float(np.percentile(dev_s, 97.5)), float(np.mean(dev_s))
                out.append(dict(
                    dataset="dev_mvtec_visa", contrast=cname, delta_mean_pp=mn, ci95_low_pp=lo, ci95_high_pp=hi,
                    verdict_050pp=_verdict(lo, hi),
                    mvtec_ci95=[ds_boots["mvtec_ad"]["macro_ci95_low_pp"], ds_boots["mvtec_ad"]["macro_ci95_high_pp"]],
                    visa_ci95=[ds_boots["visa"]["macro_ci95_low_pp"], ds_boots["visa"]["macro_ci95_high_pp"]],
                ))

    # Holdouts from blind_maps_cache
    blind_dir = drive_out / "blind_maps_cache"
    if blind_dir.is_dir():
        for ds_lbl, cats, sub in [
            ("mpdd", DATASET_SOURCES["mpdd"]["categories"], "all"),
            ("mvtec_loco", DATASET_SOURCES["mvtec_loco"]["categories"], "all"),
            ("mvtec_loco", DATASET_SOURCES["mvtec_loco"]["categories"], "structural"),
            ("mvtec_loco", DATASET_SOURCES["mvtec_loco"]["categories"], "logical"),
            ("mvtec_ad2", DATASET_SOURCES["mvtec_ad2"]["categories"], "test_public"),
        ]:
            for cname, ka, kb in [
                ("posthoc_Bplus256_vs_FP16full", "adaptive_int8_256k", "top_fp16_full"),
                ("posthoc_top8_256_vs_FP16full", "top_int8_256k", "top_fp16_full"),
                ("posthoc_DCT4full_vs_FP16full", "adaptive_int4_dct_full", "top_fp16_full"),
            ]:
                items = []
                for cat in cats:
                    p = blind_dir / f"{ds_lbl}__{cat}__{sub}.npz"
                    if not p.is_file():
                        continue
                    with np.load(p, allow_pickle=False) as z:
                        validate_npz_mask_geometry(z, ds_lbl, p)
                        if ka not in z or kb not in z:
                            continue
                        item = {"category": cat, "masks": z["masks"].astype(bool), "maps_a": z[ka].astype(np.float32), "maps_b": z[kb].astype(np.float32)}
                        if "valid_loc" in z:
                            item["valid_loc"] = z["valid_loc"].astype(bool)
                        elif "labels" in z:
                            item["labels"] = z["labels"].astype(np.int64)
                        items.append(item)
                if len(items) == len(cats):
                    b = paired_image_bootstrap(items, n_resamples=n_resamples, fpr_cap=0.05, seed=0)
                    lo, hi = b["macro_ci95_low_pp"], b["macro_ci95_high_pp"]
                    out.append(dict(
                        dataset=f"{ds_lbl}__{sub}", contrast=cname, delta_mean_pp=b["macro_delta_mean_pp"],
                        ci95_low_pp=lo, ci95_high_pp=hi, verdict_050pp=_verdict(lo, hi),
                    ))

    (drive_out / "posthoc_fidelity_bootstrap_256k.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _qr_specs() -> list[tuple[str, SubspaceCodecConfig]]:
    specs = []
    for side, codec in [("top", "int8"), ("adaptive", "int8"), ("adaptive", "int4_raw"), ("adaptive", "int4_dct")]:
        for cap_lbl, cap_b in [("full", None), ("256k", 256 * 1024), ("64k", 64 * 1024)]:
            for use_qr in (True, False):
                tag = f"{side}_{codec}_{cap_lbl}_{'qr1' if use_qr else 'qr0'}"
                specs.append((tag, SubspaceCodecConfig(side, codec, use_qr=use_qr, budget_bytes=cap_b)))
    return specs


def run_part2_ad2_mechanism_and_qr(
    drive_out: Path,
    datasets_dir: Path,
    encoder: torch.nn.Module,
    device: torch.device,
    ckpt: AtomicDriveCheckpoint,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Run AD 2 FP32 band decomposition + real INT8 overlay + AD 2 QR ablation on shared features."""
    from sc203_bplus.features import extract_single_pass_features

    print("\n=== [Part 2] Post-Hoc MVTec AD 2 Mechanism Audit (Codex's 3 Quantities) + AD 2 QR Ablation ===", flush=True)
    ad2_dir = datasets_dir / "mvtec_ad2"
    mech_rows: list[dict] = []
    pr_rows: list[dict] = []
    qr_rows: list[dict] = []

    qr_specs = _qr_specs()
    for cat in DATASET_SOURCES["mvtec_ad2"]["categories"]:
        uid = f"stage5_ad2_mech_qr/{cat}"
        kspec = {"ds": "mvtec_ad2", "cat": cat, "v": 1}
        cached = ckpt.load(uid, kspec)
        if cached is not None:
            mech_rows.extend(cached["mech"])
            pr_rows.extend(cached["pr"])
            qr_rows.extend(cached["qr"])
            continue

        print(f"  [AD2 Mech+QR] {cat}...", flush=True)
        sp = load_mvtec_ad2_split(ad2_dir, cat)
        orig_fracs = compute_ad2_orig_region_fracs(ad2_dir, cat, sp["masks"])
        tmp_mm = Path("/content/tmp_s5_ad2") / cat
        if tmp_mm.exists():
            shutil.rmtree(tmp_mm, ignore_errors=True)
        bf = extract_single_pass_features(sp["splits"]["build"]["paths"], encoder, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
        pf = extract_single_pass_features(sp["splits"]["test_public"]["paths"], encoder, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "pub")

        sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
        ev = ExtendedLocalization(sp["masks"]).on_device(device)

        # Get EXACT ranks (m_t, m_c) produced by the locked 256 KiB allocator
        enc_t256 = encode_class_bank(sps, SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024))
        enc_m256 = encode_class_bank(sps, SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024))
        mt_392, mt_784 = enc_t256["cols_per_scale"]
        mc_392, mc_784 = enc_m256["cols_per_scale"]

        # Exact FP32 band maps per scale
        s0_392 = _fp32_band_map(pf["sub_392"], sps[0], sps[0].k_top, sps[0].dim, device)
        s0_784 = _fp32_band_map(pf["sub_784"], sps[1], sps[1].k_top, sps[1].dim, device)
        dt_392 = _fp32_band_map(pf["sub_392"], sps[0], mt_392, sps[0].k_top, device)
        dt_784 = _fp32_band_map(pf["sub_784"], sps[1], mt_784, sps[1].k_top, device)
        dm_392 = _fp32_band_map(pf["sub_392"], sps[0], sps[0].k_top, sps[0].dim - mc_392, device)
        dm_784 = _fp32_band_map(pf["sub_784"], sps[1], sps[1].k_top, sps[1].dim - mc_784, device)

        sT_392, sT_784 = s0_392 + dt_392, s0_784 + dt_784
        sM_392 = _fp32_band_map(pf["sub_392"], sps[0], sps[0].dim - mc_392, sps[0].dim, device)
        sM_784 = _fp32_band_map(pf["sub_784"], sps[1], sps[1].dim - mc_784, sps[1].dim, device)

        # Real quantized maps at exact same 256 KiB / full configs for direct FP32-vs-INT8 overlay
        real_maps: dict[str, torch.Tensor] = {}
        for rname, rcfg in [
            ("real_top_int8_256k", SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024)),
            ("real_adaptive_int8_256k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024)),
            ("real_adaptive_int8_full", SubspaceCodecConfig("adaptive", "int8")),
            ("real_adaptive_int4_dct_full", SubspaceCodecConfig("adaptive", "int4_dct")),
        ]:
            re_enc = encode_class_bank(sps, rcfg)
            re_ld = load_class_bank(re_enc["payload"], device, compute_diagnostics=False)
            _, rmp = score_multiscale_bank([pf["sub_392"], pf["sub_784"]], re_ld, device)
            real_maps[rname] = rmp

        variants_to_eval = [
            ("fp32_s0_full", "fused", 0.4 * s0_392 + 0.6 * s0_784),
            ("fp32_sT_top256", "fused", 0.4 * sT_392 + 0.6 * sT_784),
            ("fp32_sM_minor256", "fused", 0.4 * sM_392 + 0.6 * sM_784),
            ("fp32_s0_full", "scale_392", s0_392),
            ("fp32_sT_top256", "scale_392", sT_392),
            ("fp32_sM_minor256", "scale_392", sM_392),
            ("fp32_s0_full", "scale_784", s0_784),
            ("fp32_sT_top256", "scale_784", sT_784),
            ("fp32_sM_minor256", "scale_784", sM_784),
            ("real_top_int8_256k", "fused", real_maps["real_top_int8_256k"]),
            ("real_adaptive_int8_256k", "fused", real_maps["real_adaptive_int8_256k"]),
            ("real_adaptive_int8_full", "fused", real_maps["real_adaptive_int8_full"]),
            ("real_adaptive_int4_dct_full", "fused", real_maps["real_adaptive_int4_dct_full"]),
        ]

        # Also log raw band energy ratio (fg mean / bg mean) for Δ_top and Δ_minor
        fg_m = sp["masks"].astype(bool)
        bg_m = ~fg_m
        dt_fused = (0.4 * dt_392 + 0.6 * dt_784).cpu().numpy()
        dm_fused = (0.4 * dm_392 + 0.6 * dm_784).cpu().numpy()
        s0_fused_np = (0.4 * s0_392 + 0.6 * s0_784).cpu().numpy()
        dt_fg_bg = float(dt_fused[fg_m].mean() / max(dt_fused[bg_m].mean(), 1e-12)) if fg_m.any() else 0.0
        dm_fg_bg = float(dm_fused[fg_m].mean() / max(dm_fused[bg_m].mean(), 1e-12)) if fg_m.any() else 0.0
        s0_fg_bg = float(s0_fused_np[fg_m].mean() / max(s0_fused_np[bg_m].mean(), 1e-12)) if fg_m.any() else 0.0

        cat_mech: list[dict] = []
        cat_pr: list[dict] = []
        for vname, scale_lbl, m_t in variants_to_eval:
            dec = evaluate_mechanism_decomposition(sp["masks"], m_t, orig_region_fracs=orig_fracs, fpr_cap=0.05, n_recall_bins=10)
            row = dict(
                category=cat, variant=vname, scale=scale_lbl,
                mt_392=mt_392, mt_784=mt_784, mc_392=mc_392, mc_784=mc_784,
                k_top_392=sps[0].k_top, k_top_784=sps[1].k_top,
                n_regions=dec["n_regions"],
                n_small=dec["bin_counts"]["small_lt02pct"],
                n_med=dec["bin_counts"]["med_02_10pct"],
                n_large=dec["bin_counts"]["large_ge10pct"],
                aupro_05_pct=100.0 * dec["aupro_05"],
                aupro_small_pct=(100.0 * dec["bin_aupro_05"]["small_lt02pct"]) if dec["bin_aupro_05"]["small_lt02pct"] is not None else None,
                aupro_med_pct=(100.0 * dec["bin_aupro_05"]["med_02_10pct"]) if dec["bin_aupro_05"]["med_02_10pct"] is not None else None,
                aupro_large_pct=(100.0 * dec["bin_aupro_05"]["large_ge10pct"]) if dec["bin_aupro_05"]["large_ge10pct"] is not None else None,
                int_pixel_recall_05_pct=100.0 * dec["int_pixel_recall_05"],
                pixel_recall_at_05_pct=100.0 * dec["pixel_recall_at_05"],
                pixel_ap_pct=100.0 * dec["pixel_ap"],
                s0_fg_bg_ratio=s0_fg_bg, dt_fg_bg_ratio=dt_fg_bg, dm_fg_bg_ratio=dm_fg_bg,
            )
            cat_mech.append(row)
            if scale_lbl == "fused":
                pr_rec = dict(category=cat, variant=vname, pixel_ap_pct=100.0 * dec["pixel_ap"], pixel_recall_at_05_pct=100.0 * dec["pixel_recall_at_05"])
                for bi, val in enumerate(dec["ap_recall_bins"]):
                    pr_rec[f"ap_bin_{bi}"] = 100.0 * val
                cat_pr.append(pr_rec)

        # Part 3A: Load-time QR ablation on AD 2 (0 extra extraction!)
        cat_qr: list[dict] = []
        for qtag, qcfg in qr_specs:
            e = encode_class_bank(sps, qcfg)
            ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
            sc, mp = score_multiscale_bank([pf["sub_392"], pf["sub_784"]], ld, device)
            met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
            sin_vals = [d["sin_theta_max"] for d in ld["diagnostics"] if d["sin_theta_max"] is not None]
            cat_qr.append(dict(
                dataset="mvtec_ad2", category=cat, tag=qtag, side_mode=qcfg.side_mode, codec=qcfg.codec,
                budget_kib=(qcfg.budget_bytes // 1024) if qcfg.budget_bytes is not None else -1,
                use_qr=int(qcfg.use_qr), raw_kib=e["raw_bytes"] / 1024.0,
                orthonorm_err_max=max(d["orthonorm_fro_err"] for d in ld["diagnostics"]),
                sin_theta_max=max(sin_vals) if sin_vals else None,
                aupro_05_pct=100.0 * met["aupro_05"], pixel_ap_pct=100.0 * met["pixel_ap"],
                image_auroc_pct=100.0 * met["image_auroc"],
            ))

        ckpt.save(uid, kspec, {"mech": cat_mech, "pr": cat_pr, "qr": cat_qr})
        mech_rows.extend(cat_mech)
        pr_rows.extend(cat_pr)
        qr_rows.extend(cat_qr)

        del bf, pf, ev
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()

    _write_csv(drive_out / "posthoc_ad2_mechanism.csv", mech_rows)
    _write_csv(drive_out / "posthoc_ad2_pr_bins.csv", pr_rows)
    return mech_rows, pr_rows, qr_rows


def run_part3_dev_qr_ablation(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    encoder: torch.nn.Module,
    device: torch.device,
    ckpt: AtomicDriveCheckpoint,
) -> list[dict]:
    """Run Load-Time QR Ablation (`use_qr=True vs False`) on Dev MVTec AD (15) + VisA (12)."""
    from sc203_bplus.features import extract_single_pass_features

    print("\n=== [Part 3B] Load-Time QR Ablation on Dev (MVTec AD 15 + VisA 12) ===", flush=True)
    qr_specs = _qr_specs()
    rows: list[dict] = []
    for ds in ("mvtec_ad", "visa"):
        pp = DATASET_SOURCES[ds]["preprocessing"]
        for cat in DATASET_SOURCES[ds]["categories"]:
            uid = f"stage5_dev_qr/{ds}__{cat}"
            kspec = {"ds": ds, "cat": cat, "v": 1}
            if pp != "full-frame":
                kspec["mask_preprocessing"] = pp
            cached = ckpt.load(uid, kspec)
            if cached is not None:
                rows.extend(cached)
                continue
            print(f"  [Dev QR] {ds}/{cat}...", flush=True)
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds, preprocessing=pp)
            tmp_mm = Path("/content/tmp_s5_qr") / f"{ds}__{cat}"
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], encoder, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
            tf = extract_single_pass_features(sp["splits"]["test"]["paths"], encoder, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "test")
            sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
            vloc = sp["valid_loc"]
            ev = ExtendedLocalization(sp["masks"][vloc] if not vloc.all() else sp["masks"]).on_device(device)
            cat_rows = []
            for qtag, qcfg in qr_specs:
                e = encode_class_bank(sps, qcfg)
                ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
                sc, mp = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
                met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
                sin_vals = [d["sin_theta_max"] for d in ld["diagnostics"] if d["sin_theta_max"] is not None]
                cat_rows.append(dict(
                    dataset=ds, category=cat, tag=qtag, side_mode=qcfg.side_mode, codec=qcfg.codec,
                    budget_kib=(qcfg.budget_bytes // 1024) if qcfg.budget_bytes is not None else -1,
                    use_qr=int(qcfg.use_qr), raw_kib=e["raw_bytes"] / 1024.0,
                    orthonorm_err_max=max(d["orthonorm_fro_err"] for d in ld["diagnostics"]),
                    sin_theta_max=max(sin_vals) if sin_vals else None,
                    aupro_05_pct=100.0 * met["aupro_05"], pixel_ap_pct=100.0 * met["pixel_ap"],
                    image_auroc_pct=100.0 * met["image_auroc"],
                ))
            ckpt.save(uid, kspec, cat_rows)
            rows.extend(cat_rows)
            del bf, tf, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()
    return rows


def plot_fig2_ad2_mechanism(drive_out: Path, mech_rows: list[dict], pr_rows: list[dict]) -> None:
    """Plot publication-ready 3-panel Figure 2 explaining the MVTec AD 2 AUPRO-vs-PixelAP reversal."""
    fused = [r for r in mech_rows if r["scale"] == "fused"]
    by_var = {}
    for r in fused:
        by_var.setdefault(r["variant"], []).append(r)

    def _mean_metric(vname: str, key: str) -> float:
        vals = [r[key] for r in by_var[vname] if r[key] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    ref = "fp32_s0_full"
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel 1: Quantity (1) Region-Size Stratified ΔAUPRO@0.05 + Quantity (2) ΔIntPixRec@0.05 + ΔPixelAP (FP32 vs real INT8)
    metrics_keys = [
        ("aupro_05_pct", "AUPRO@5\n(All)"),
        ("aupro_small_pct", "AUPRO@5\n(Small<0.2%)"),
        ("aupro_med_pct", "AUPRO@5\n(Med 0.2-1%)"),
        ("aupro_large_pct", "AUPRO@5\n(Large>=1%)"),
        ("int_pixel_recall_05_pct", "IntPixRec@5\n(Per-Pixel)"),
        ("pixel_ap_pct", "Pixel AP\n(All Recall)"),
    ]
    x = np.arange(len(metrics_keys))
    w = 0.20
    plot_series = [
        ("fp32_sT_top256", "FP32 s0 + Δ_top (256k)", "#e67e22", 0.90),
        ("real_top_int8_256k", "Real top-INT8 (256k)", "#d35400", 0.55),
        ("fp32_sM_minor256", "FP32 s0 - Δ_minor (256k)", "#2980b9", 0.90),
        ("real_adaptive_int8_256k", "Real B+ INT8 (256k)", "#1f618d", 0.55),
    ]
    for i, (vn, lbl, col, alp) in enumerate(plot_series):
        deltas = [_mean_metric(vn, k) - _mean_metric(ref, k) for k, _ in metrics_keys]
        axes[0].bar(x + (i - 1.5) * w, deltas, width=w, label=lbl, color=col, alpha=alp, edgecolor="black", linewidth=0.5)
    axes[0].axhline(0.0, color="black", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metrics_keys], fontsize=8)
    axes[0].set_ylabel("Delta vs Exact FP32 Full-Rank s0 (pp)")
    axes[0].set_title("(a) Region-Size AUPRO vs Per-Pixel Recall vs AP", fontsize=10, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="best")

    # Panel 2: Per-class ΔAUPRO@5 vs ΔIntPixRec@5 for top@256 (FP32 vs INT8 overlay)
    cats = list(DATASET_SOURCES["mvtec_ad2"]["categories"])
    cx = np.arange(len(cats))
    ref_by_c = {r["category"]: r for r in by_var[ref]}
    sT_by_c = {r["category"]: r for r in by_var["fp32_sT_top256"]}
    rT_by_c = {r["category"]: r for r in by_var["real_top_int8_256k"]}
    sM_by_c = {r["category"]: r for r in by_var["fp32_sM_minor256"]}
    axes[1].bar(cx - 0.2, [sT_by_c[c]["aupro_05_pct"] - ref_by_c[c]["aupro_05_pct"] for c in cats], width=0.35, color="#e67e22", alpha=0.85, label="FP32 sT ΔAUPRO@5")
    axes[1].scatter(cx - 0.2, [rT_by_c[c]["aupro_05_pct"] - ref_by_c[c]["aupro_05_pct"] for c in cats], color="black", marker="x", s=35, zorder=5, label="Real top-INT8 ΔAUPRO@5")
    axes[1].bar(cx + 0.2, [sT_by_c[c]["pixel_ap_pct"] - ref_by_c[c]["pixel_ap_pct"] for c in cats], width=0.35, color="#c0392b", alpha=0.75, label="FP32 sT ΔPixel AP")
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(cats, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Delta vs FP32 s0 (pp)")
    axes[1].set_title("(b) Per-Class AD 2 Reversal (top@256 vs s0)", fontsize=10, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="best")

    # Panel 3: Quantity (3) Recall-Binned ΔPixel AP Contribution (sum == exact ΔPixel AP)
    pr_by_var = {}
    for r in pr_rows:
        pr_by_var.setdefault(r["variant"], []).append(r)
    bins_x = np.arange(10)
    bin_labels = [f"{i*10}-{(i+1)*10}%" for i in range(10)]
    ref_bins = np.mean([[r[f"ap_bin_{i}"] for i in range(10)] for r in pr_by_var[ref]], axis=0)
    sT_bins = np.mean([[r[f"ap_bin_{i}"] for i in range(10)] for r in pr_by_var["fp32_sT_top256"]], axis=0)
    rT_bins = np.mean([[r[f"ap_bin_{i}"] for i in range(10)] for r in pr_by_var["real_top_int8_256k"]], axis=0)
    sM_bins = np.mean([[r[f"ap_bin_{i}"] for i in range(10)] for r in pr_by_var["fp32_sM_minor256"]], axis=0)
    rM_bins = np.mean([[r[f"ap_bin_{i}"] for i in range(10)] for r in pr_by_var["real_adaptive_int8_256k"]], axis=0)

    axes[2].plot(bins_x, sT_bins - ref_bins, "-o", color="#e67e22", linewidth=2.0, label="FP32 sT - s0")
    axes[2].plot(bins_x, rT_bins - ref_bins, "--s", color="#d35400", linewidth=1.4, label="Real top-INT8 - s0")
    axes[2].plot(bins_x, sM_bins - ref_bins, "-^", color="#2980b9", linewidth=2.0, label="FP32 sM - s0")
    axes[2].plot(bins_x, rM_bins - ref_bins, "--d", color="#1f618d", linewidth=1.4, label="Real B+ INT8 - s0")
    rec_at_05 = float(np.mean([r["pixel_recall_at_05_pct"] for r in pr_by_var[ref]]))
    axes[2].axvline(rec_at_05 / 10.0 - 0.5, color="gray", linestyle=":", linewidth=1.5, label=f"Mean Recall@5%FPR ({rec_at_05:.1f}%)")
    axes[2].axhline(0.0, color="black", linewidth=0.9)
    axes[2].set_xticks(bins_x)
    axes[2].set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=7.5)
    axes[2].set_ylabel("ΔPixel AP Contribution per Bin (pp)")
    axes[2].set_title("(c) Where Pixel AP Diverges Along Recall Curve", fontsize=10, fontweight="bold")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7.2, loc="best")

    plt.tight_layout()
    plt.savefig(drive_out / "fig2_ad2_mechanism.png")
    plt.close(fig)


def write_summary_report(
    drive_out: Path,
    fid_boots: list[dict],
    mech_rows: list[dict],
    qr_rows: list[dict],
) -> None:
    lines = ["# STAGE 5 (POST-HOC) — AD 2 MECHANISM AUDIT, LOAD-TIME QR ABLATION & FIDELITY CIs", ""]

    if fid_boots:
        lines.extend([
            "## 1. Post-Hoc Compression Fidelity Paired Bootstrap CIs (vs Uncompressed `top_fp16_full`)",
            "| Dataset | Contrast | Delta Mean (pp) | 95% CI (pp) | Verdict (±0.50 pp) |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ])
        for b in fid_boots:
            lines.append(
                f"| `{b['dataset']}` | `{b['contrast']}` | {b['delta_mean_pp']:+.3f} "
                f"| [{b['ci95_low_pp']:+.3f}, {b['ci95_high_pp']:+.3f}] | **{b['verdict_050pp']}** |"
            )
        lines.append("")

    fused = [r for r in mech_rows if r["scale"] == "fused"]
    if fused:
        lines.extend([
            "## 2. MVTec AD 2 `test_public` Exact 3-Quantity Mechanism Decomposition (Fused 0.4/0.6, 8 classes)",
            "| Variant | AUPRO@5 (All) | Small (<0.2%) | Med (0.2–1%) | Large (>=1%) | IntPixRec@5 | Recall@5%FPR | Pixel AP |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for v in list(dict.fromkeys(r["variant"] for r in fused)):
            sub = [r for r in fused if r["variant"] == v]
            def _m(k):
                vs = [r[k] for r in sub if r[k] is not None]
                return f"{np.mean(vs):.2f}%" if vs else "—"
            lines.append(
                f"| `{v}` | **{_m('aupro_05_pct')}** | {_m('aupro_small_pct')} | {_m('aupro_med_pct')} | {_m('aupro_large_pct')} "
                f"| **{_m('int_pixel_recall_05_pct')}** | {_m('pixel_recall_at_05_pct')} | **{_m('pixel_ap_pct')}** |"
            )
        lines.append("")

    if qr_rows:
        lines.extend([
            "## 3. Load-Time QR Ablation (`use_qr=True` vs `use_qr=False`)",
            "| Dataset | Side / Codec | Budget | `use_qr` | Orthonorm Err | `sin(theta_max)` | AUPRO@5 | Pixel AP | I-AUROC |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for ds in list(dict.fromkeys(r["dataset"] for r in qr_rows)):
            dsub = [r for r in qr_rows if r["dataset"] == ds]
            for tag in list(dict.fromkeys(r["tag"] for r in dsub)):
                sub = [r for r in dsub if r["tag"] == tag]
                r0 = sub[0]
                bud = "full" if r0["budget_kib"] == -1 else f"{r0['budget_kib']}k"
                oe = np.mean([r["orthonorm_err_max"] for r in sub])
                sn = np.mean([r["sin_theta_max"] for r in sub if r["sin_theta_max"] is not None])
                a5 = np.mean([r["aupro_05_pct"] for r in sub])
                pa = np.mean([r["pixel_ap_pct"] for r in sub])
                ia = np.mean([r["image_auroc_pct"] for r in sub])
                lines.append(f"| `{ds}` | `{r0['side_mode']}_{r0['codec']}` | `{bud}` | `{r0['use_qr']}` | {oe:.4f} | {sn:.4f} | **{a5:.2f}%** | {pa:.2f}% | {ia:.2f}% |")
        lines.append("")

    report = "\n".join(lines) + "\n"
    (drive_out / "POSTHOC_MECHANISM_AND_QR_REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--part1-only", action="store_true", help="Only refresh Part 1 post-hoc fidelity bootstrap (0s GPU)")
    ap.add_argument("--qr-dev", action="store_true", help="Also run QR ablation on Dev MVTec AD (15) + VisA (12)")
    args = ap.parse_args()

    # Part 1: Post-hoc Fidelity Bootstrap CIs (0s GPU)
    fid_boots = run_part1_fidelity_bootstrap(args.drive_out, n_resamples=args.bootstrap)
    if args.part1_only:
        print("[STAGE 5 PART 1 COMPLETE]", flush=True)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = AtomicDriveCheckpoint(args.drive_out / "checkpoints")

    # Part 2: AD 2 Exact 3-Quantity Mechanism Decomposition + AD 2 QR Ablation
    from sc203_bplus.features import load_dinov2_encoder

    encoder = load_dinov2_encoder("b14", device, max_block=8)
    mech_rows, pr_rows, qr_rows = run_part2_ad2_mechanism_and_qr(args.drive_out, args.datasets_dir, encoder, device, ckpt)
    plot_fig2_ad2_mechanism(args.drive_out, mech_rows, pr_rows)

    # Part 3B (optional): Dev QR Ablation on MVTec AD + VisA
    if args.qr_dev:
        dev_qr = run_part3_dev_qr_ablation(args.drive_out, args.datasets_dir, args.manifests_dir, encoder, device, ckpt)
        qr_rows.extend(dev_qr)
    else:
        existing_qr = args.drive_out / "posthoc_qr_ablation.csv"
        if existing_qr.is_file():
            with existing_qr.open("r", encoding="utf-8") as f:
                prev_non_ad2 = [r for r in csv.DictReader(f) if r.get("dataset") != "mvtec_ad2"]
            if prev_non_ad2:
                print(
                    f"[WARNING] Existing {existing_qr.name} had {len(prev_non_ad2)} non-AD2 rows that are omitted "
                    "because --qr-dev was not passed.",
                    flush=True,
                )

    _write_csv(args.drive_out / "posthoc_qr_ablation.csv", qr_rows)
    write_summary_report(args.drive_out, fid_boots, mech_rows, qr_rows)
    print("[STAGE 5 POST-HOC COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
