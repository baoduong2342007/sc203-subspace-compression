"""Audit MVTec AD 2 test_public ClassF1 vs flag-everything baseline for B+@256k and S2@64k.

Mirrors the exact SC203 submission thresholding & binarization rule from:
  - sc203_bplus/runners/stage8_paper_closure.py (val_thr_995 = np.quantile(v_mp, 0.995) before resize)
  - sc203_bplus/datasets_extra.py (bilinear upsample to native (orig_h, orig_w), bmask = up >= thr)

Also computes exact native-resolution pixel SegF1 and verifies parity against:
  - sc203_bplus/results/stage4_ad2_public.csv (adaptive_int8_256k val_thr_995)
  - sc203_bplus/results/stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/ad2_private_s2_submission_manifest.json
    (S2_64k val_thr_995 and bank_sha256)

Usage (Colab / GPU machine with timm and MVTec AD 2):
  python sc203_bplus/runners/audit_ad2_public_classf1.py --datasets-dir /content/datasets --out-dir /content/ad2_classf1_audit_rerun

Quick local self-test (no timm / no dataset required):
  python sc203_bplus/runners/audit_ad2_public_classf1.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def compute_binary_classification_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Compute exact TP/FP/TN/FN, normal flag rate, real ClassF1, and flag-all ClassF1."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")

    n_total = int(yt.size)
    n_good = int((yt == 0).sum())
    n_bad = int((yt == 1).sum())

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())

    denom_real = 2 * tp + fp + fn
    class_f1 = (2.0 * tp / denom_real) if denom_real > 0 else 0.0

    # Trivial flag-everything baseline: y_pred = 1 for all images -> TP=n_bad, FP=n_good, FN=0
    denom_all = 2 * n_bad + n_good
    flag_all_f1 = (2.0 * n_bad / denom_all) if denom_all > 0 else 0.0

    good_flag_rate = (fp / n_good) if n_good > 0 else 0.0
    bad_flag_rate = (tp / n_bad) if n_bad > 0 else 0.0
    all_flag_rate = ((tp + fp) / n_total) if n_total > 0 else 0.0

    return {
        "n_total": n_total,
        "n_good": n_good,
        "n_bad": n_bad,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "good_flagged_rate_pct": 100.0 * good_flag_rate,
        "bad_flagged_rate_pct": 100.0 * bad_flag_rate,
        "all_flagged_rate_pct": 100.0 * all_flag_rate,
        "class_f1_pct": 100.0 * class_f1,
        "flag_all_f1_pct": 100.0 * flag_all_f1,
        "delta_vs_flag_all_pp": 100.0 * (class_f1 - flag_all_f1),
    }


def compute_pixel_seg_f1(gt_masks: np.ndarray, pred_masks: np.ndarray) -> float:
    """Compute category pixel-level F1 (%) matching binary segmentation masks."""
    gt = np.asarray(gt_masks, dtype=bool).ravel()
    pr = np.asarray(pred_masks, dtype=bool).ravel()
    tp = int((gt & pr).sum())
    fp = int((~gt & pr).sum())
    fn = int((gt & ~pr).sum())
    denom = 2 * tp + fp + fn
    return 100.0 * (2.0 * tp / denom) if denom > 0 else 0.0


def _load_native_gt_mask(img_p: Path, label: int, orig_w: int, orig_h: int) -> np.ndarray:
    """Load native-resolution boolean GT mask for an MVTec AD 2 test_public image."""
    if label == 0:
        return np.zeros((orig_h, orig_w), dtype=bool)
    gt_dir = img_p.parent.parent / "ground_truth" / "bad"
    cand = gt_dir / f"{img_p.stem}_mask.png"
    if not cand.exists():
        cand = gt_dir / img_p.name
    if not cand.exists():
        raise FileNotFoundError(f"Missing native GT mask for {img_p}: tried {cand}")
    with Image.open(cand) as gm:
        arr = np.asarray(gm.convert("L")) > 0
    if arr.shape != (orig_h, orig_w):
        raise ValueError(f"Native GT mask shape {arr.shape} != image {(orig_h, orig_w)} for {img_p}")
    return arr


def evaluate_native_flags_and_segf1(
    anomaly_maps: np.ndarray,
    image_paths: list[Path],
    labels: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Match export_mvtec_ad2_tiff_maps exact upsampling & thresholding (up >= thr).

    Accumulates native-resolution pixel TP/FP/FN per image to compute native SegF1.
    Returns (native_image_flags, map224_image_flags, native_seg_f1_pct).
    """
    import torch

    native_flags = np.zeros(len(image_paths), dtype=np.int64)
    map224_flags = (anomaly_maps.reshape(len(image_paths), -1).max(axis=1) >= threshold).astype(np.int64)

    pix_tp = 0
    pix_fp = 0
    pix_fn = 0

    for idx, (amap, img_p, lbl) in enumerate(zip(anomaly_maps, image_paths, labels, strict=True)):
        with Image.open(img_p) as orig:
            orig_w, orig_h = orig.size
        t = torch.as_tensor(amap, dtype=torch.float32)[None, None]
        up = torch.nn.functional.interpolate(t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0].numpy()
        bmask = up >= threshold
        native_flags[idx] = int(bool(bmask.any()))

        gt_native = _load_native_gt_mask(img_p, int(lbl), orig_w, orig_h)
        pix_tp += int((gt_native & bmask).sum())
        pix_fp += int((~gt_native & bmask).sum())
        pix_fn += int((gt_native & ~bmask).sum())

    denom = 2 * pix_tp + pix_fp + pix_fn
    native_seg_f1_pct = 100.0 * (2.0 * pix_tp / denom) if denom > 0 else 0.0
    return native_flags, map224_flags, native_seg_f1_pct


def load_reference_parity_targets() -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Load committed reference val_thr_995 (Stage 4 B+) and val_thr_995 + bank_sha256 (Stage 8 S2)."""
    bplus_thr: dict[str, float] = {}
    s4_csv = REPO_ROOT / "sc203_bplus" / "results" / "stage4_ad2_public.csv"
    if s4_csv.is_file():
        with s4_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("model") == "adaptive_int8_256k":
                    bplus_thr[row["category"]] = float(row["val_thr_995"])

    s2_ref: dict[str, dict[str, Any]] = {}
    s8_manifest = (
        REPO_ROOT
        / "sc203_bplus"
        / "results"
        / "stage8_paper_closure"
        / "session3_blind_and_external"
        / "mvtec_ad2_private_s2"
        / "ad2_private_s2_submission_manifest.json"
    )
    if s8_manifest.is_file():
        doc = json.loads(s8_manifest.read_text(encoding="utf-8"))
        for entry in doc.get("categories", []):
            s2_ref[entry["category"]] = {
                "val_thr_995": float(entry["val_thr_995"]),
                "bank_sha256": str(entry["bank_sha256"]),
                "bank_raw_bytes": int(entry["bank_raw_bytes"]),
            }
    return bplus_thr, s2_ref


def run_self_test() -> None:
    """Verify metric formulas, parity loader, and real sc203_bplus imports (no dataset/timm needed)."""
    from sc203_bplus.runners.stage7_v3_optim import compute_build_cov_f64
    from sc203_bplus.stage8_mechanisms import encode_stage8_subspace_bank
    from sc203_bplus.subspace_codec import SubspaceCodecConfig, encode_class_bank, fit_pca_spectrum

    assert callable(compute_build_cov_f64)
    assert callable(encode_stage8_subspace_bank)
    assert callable(encode_class_bank)
    assert callable(fit_pca_spectrum)
    assert SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024).codec == "int8"

    bplus_thr, s2_ref = load_reference_parity_targets()
    assert len(bplus_thr) == 8, f"Expected 8 Stage 4 B+ ref thresholds, got {len(bplus_thr)}"
    assert len(s2_ref) == 8, f"Expected 8 Stage 8 S2 ref entries, got {len(s2_ref)}"

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)  # 60% bad
    y_all = np.ones_like(y_true)
    st_all = compute_binary_classification_stats(y_true, y_all)
    assert st_all["tp"] == 6 and st_all["fp"] == 4 and st_all["tn"] == 0 and st_all["fn"] == 0
    assert abs(st_all["class_f1_pct"] - 75.0) < 1e-9
    assert abs(st_all["flag_all_f1_pct"] - 75.0) < 1e-9
    assert abs(st_all["delta_vs_flag_all_pp"]) < 1e-9
    assert abs(st_all["good_flagged_rate_pct"] - 100.0) < 1e-9

    y_perf = y_true.copy()
    st_perf = compute_binary_classification_stats(y_true, y_perf)
    assert abs(st_perf["class_f1_pct"] - 100.0) < 1e-9
    assert abs(st_perf["delta_vs_flag_all_pp"] - 25.0) < 1e-9
    assert abs(st_perf["good_flagged_rate_pct"] - 0.0) < 1e-9

    gt_m = np.array([[[1, 0], [0, 0]]], dtype=bool)
    pr_m = np.array([[[1, 1], [0, 0]]], dtype=bool)
    assert abs(compute_pixel_seg_f1(gt_m, pr_m) - (200.0 / 3.0)) < 1e-9
    print(
        f"[SELF-TEST PASS] Imports, 8/8 B+ & S2 parity refs "
        f"(can thr B+={bplus_thr['can']:.6f}, S2={s2_ref['can']['val_thr_995']:.6f}), "
        f"ClassF1, FlagAll, and SegF1 checks passed."
    )


def run_audit(datasets_dir: Path, out_dir: Path, batch_size: int = 4) -> None:
    import torch

    from sc203_bplus.datasets_extra import DATASET_SOURCES, ensure_dataset, load_mvtec_ad2_split
    from sc203_bplus.features import extract_single_pass_features, load_dinov2_encoder
    from sc203_bplus.runners.stage7_v3_optim import compute_build_cov_f64
    from sc203_bplus.stage8_mechanisms import encode_stage8_subspace_bank
    from sc203_bplus.subspace_codec import (
        SubspaceCodecConfig,
        encode_class_bank,
        fit_pca_spectrum,
        load_class_bank,
        score_multiscale_bank,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ad2_dir = ensure_dataset("mvtec_ad2", datasets_dir, delete_archive=False)
    encoder = load_dinov2_encoder("b14", device, max_block=8)
    bplus_ref_thr, s2_ref_manifest = load_reference_parity_targets()

    rows: list[dict[str, Any]] = []
    tmp_root = out_dir / "_tmp_memmap"
    shutil.rmtree(tmp_root, ignore_errors=True)

    try:
        for cat in DATASET_SOURCES["mvtec_ad2"]["categories"]:
            print(f"[AD2 ClassF1 Audit] {cat}...", flush=True)
            sp = load_mvtec_ad2_split(ad2_dir, cat)
            cat_tmp = tmp_root / cat
            shutil.rmtree(cat_tmp, ignore_errors=True)

            bf = extract_single_pass_features(
                sp["splits"]["build"]["paths"], encoder, device, "full-frame",
                batch_size=batch_size, include_v1_v2=False, memmap_dir=cat_tmp / "build",
            )
            vf = extract_single_pass_features(
                sp["splits"]["calibration"]["paths"], encoder, device, "full-frame",
                batch_size=batch_size, include_v1_v2=False, memmap_dir=cat_tmp / "val",
            )
            pf = extract_single_pass_features(
                sp["splits"]["test_public"]["paths"], encoder, device, "full-frame",
                batch_size=batch_size, include_v1_v2=False, memmap_dir=cat_tmp / "pub",
            )

            b_t = [bf["sub_392"], bf["sub_784"]]
            v_t = [vf["sub_392"], vf["sub_784"]]
            p_t = [pf["sub_392"], pf["sub_784"]]
            sps = [fit_pca_spectrum(t, device=device) for t in b_t]
            covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]

            arms = {
                "Bplus_256k": encode_class_bank(
                    sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)
                ),
                "S2_64k": encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, solver="gptq"),
            }

            y_true = sp["labels"]
            gt_masks_224 = sp["masks"]
            pub_paths = sp["splits"]["test_public"]["paths"]

            for arm_name, enc in arms.items():
                ld = load_class_bank(enc["payload"], device)
                _, v_mp = score_multiscale_bank(v_t, ld, device)
                thr = float(np.quantile(v_mp.detach().cpu().numpy().ravel(), 0.995))

                _, p_mp = score_multiscale_bank(p_t, ld, device)
                p_np = p_mp.detach().cpu().numpy()

                native_pred, map224_pred, seg_f1_native = evaluate_native_flags_and_segf1(p_np, pub_paths, y_true, thr)
                st_native = compute_binary_classification_stats(y_true, native_pred)
                st_224 = compute_binary_classification_stats(y_true, map224_pred)
                seg_f1_224 = compute_pixel_seg_f1(gt_masks_224, p_np >= thr)

                ref_thr: float | None = None
                thr_abs_diff: float | None = None
                sha_match: bool | None = None
                if arm_name == "Bplus_256k" and cat in bplus_ref_thr:
                    ref_thr = bplus_ref_thr[cat]
                    thr_abs_diff = abs(thr - ref_thr)
                elif arm_name == "S2_64k" and cat in s2_ref_manifest:
                    ref_thr = s2_ref_manifest[cat]["val_thr_995"]
                    thr_abs_diff = abs(thr - ref_thr)
                    sha_match = enc["payload_sha256"] == s2_ref_manifest[cat]["bank_sha256"]

                row = {
                    "category": cat,
                    "arm": arm_name,
                    "bank_raw_bytes": int(enc["raw_bytes"]),
                    "bank_sha256": str(enc["payload_sha256"]),
                    "val_thr_995": thr,
                    "ref_val_thr_995": ref_thr,
                    "thr_abs_diff": thr_abs_diff,
                    "s2_sha256_match": sha_match,
                    **st_native,
                    "map224_good_flagged_rate_pct": st_224["good_flagged_rate_pct"],
                    "map224_class_f1_pct": st_224["class_f1_pct"],
                    "seg_f1_native_pct": seg_f1_native,
                    "seg_f1_224_pct": seg_f1_224,
                }
                rows.append(row)
                parity_str = f"thr_diff={thr_abs_diff:.2e}" if thr_abs_diff is not None else "thr_diff=n/a"
                if sha_match is not None:
                    parity_str += f" sha_match={sha_match}"
                print(
                    f"  {arm_name:10s} | good_flagged={row['good_flagged_rate_pct']:6.2f}% "
                    f"| ClassF1={row['class_f1_pct']:6.2f}% vs FlagAll={row['flag_all_f1_pct']:6.2f}% "
                    f"(delta={row['delta_vs_flag_all_pp']:+6.2f} pp) | SegF1_nat={seg_f1_native:5.2f}% | {parity_str}",
                    flush=True,
                )

            del bf, vf, pf
            shutil.rmtree(cat_tmp, ignore_errors=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    csv_path = out_dir / "ad2_public_classf1_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, Any] = {}
    for arm_name in ("Bplus_256k", "S2_64k"):
        sub = [r for r in rows if r["arm"] == arm_name]
        thr_diffs = [r["thr_abs_diff"] for r in sub if r["thr_abs_diff"] is not None]
        sha_checks = [r["s2_sha256_match"] for r in sub if r["s2_sha256_match"] is not None]
        summary[arm_name] = {
            "n_categories": len(sub),
            "mean_good_flagged_rate_pct": float(np.mean([r["good_flagged_rate_pct"] for r in sub])),
            "mean_bad_flagged_rate_pct": float(np.mean([r["bad_flagged_rate_pct"] for r in sub])),
            "mean_class_f1_pct": float(np.mean([r["class_f1_pct"] for r in sub])),
            "mean_flag_all_f1_pct": float(np.mean([r["flag_all_f1_pct"] for r in sub])),
            "mean_delta_vs_flag_all_pp": float(np.mean([r["delta_vs_flag_all_pp"] for r in sub])),
            "mean_seg_f1_native_pct": float(np.mean([r["seg_f1_native_pct"] for r in sub])),
            "mean_seg_f1_224_pct": float(np.mean([r["seg_f1_224_pct"] for r in sub])),
            "max_thr_abs_diff": float(max(thr_diffs)) if thr_diffs else None,
            "s2_sha256_matches": f"{sum(bool(x) for x in sha_checks)}/{len(sha_checks)}" if sha_checks else None,
        }

    json_path = out_dir / "ad2_public_classf1_audit.json"
    json_path.write_text(json.dumps({"summary": summary, "per_category": rows}, indent=2), encoding="utf-8")
    print("\n=== MACRO SUMMARY (MVTec AD 2 test_public, 8 classes) ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {csv_path}\nSaved: {json_path}")


def main() -> None:
    default_out = Path("/content/ad2_classf1_audit_rerun")
    ap = argparse.ArgumentParser(description="Audit MVTec AD 2 test_public ClassF1 vs flag-everything baseline.")
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--out-dir", type=Path, default=default_out, help="Output directory (kept separate from locked results/ by default).")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--self-test", action="store_true", help="Run local unit check without dataset/timm.")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_audit(args.datasets_dir, args.out_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
