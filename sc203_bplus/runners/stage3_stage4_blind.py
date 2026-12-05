"""Stage 3 (Robustness, S/14, L4 Profiling, Heatmaps) & Stage 4 (SHA-256 Lock + Blind Suite: BTAD, MPDD, LOCO, AD2).

GUARDED: Must only be executed AFTER reviewing STAGE2_CHECKPOINT_REPORT.md + STAGE1_BOOTSTRAP_REAUDIT.md
and passing --approve-v3-lock!

Locked Pipeline (post Stage 2 Codex checkpoint):
  - Shared backbone feature tap: DINOv2-B/14 blocks 5..8 at 392+784, head-free (alpha=None, ctx=False,
    global=none, blur k=3 sigma=4.0, equal 50/50 budget split, contiguous minor truncation).
  - Primary operating point: B+ (`adaptive-INT8 + QR`) at full-rank (H1) and 256 KiB hard cap (H2).
  - Ultra-compact codec: v3-DCT4 (`adaptive-2D-DCT-INT4 + QR`) at full-rank, 128 KiB, and 64 KiB
    (with `DCT4 vs adaptive-INT8 @ 64 KiB` pre-locked as the ultra-low-budget blind contrast).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from sc203_bplus import PROTOCOL_VERSION
from sc203_bplus.ablation_heads import nested_subsample_indices, run_v3_system_ablation_variant
from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    ensure_dataset,
    expected_mask_geometry,
    export_mvtec_ad2_tiff_maps,
    load_locked_manifest_split,
    load_mpdd_split,
    load_mvtec_ad2_split,
    load_mvtec_loco_split,
    preprocess_pil_image,
    validate_npz_mask_geometry,
)
from sc203_bplus.features import build_transform, extract_single_pass_features, load_dinov2_encoder
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)
from sc203_bplus.visualization import (
    calibrate_heatmap_by_normal_quantiles,
    shared_calibrated_vmax,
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


def _hash_package_code() -> dict[str, str]:
    pkg_root = Path(__file__).resolve().parent.parent
    out: dict[str, str] = {}
    for p in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        out[p.relative_to(pkg_root).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return out


def _verdict_050(low: float, high: float) -> str:
    if low > 0.50:
        return "WIN (> +0.50 pp)"
    if high < -0.50:
        return "LOSS (< -0.50 pp)"
    if low >= -0.50 and high <= 0.50:
        return "EQUIVALENT (within +-0.50 pp)"
    return "INCONCLUSIVE"


def _pack_eval_row(
    dataset: str,
    category: str,
    model: str,
    cfg: SubspaceCodecConfig,
    sps: list,
    enc: dict,
    ld: dict,
    met: dict,
    *,
    extra: dict | None = None,
) -> dict:
    sin_vals = [d["sin_theta_max"] for d in ld["diagnostics"] if d["sin_theta_max"] is not None]
    row = dict(
        dataset=dataset,
        category=category,
        model=model,
        side_mode=cfg.side_mode,
        codec=cfg.codec,
        budget_kib=(cfg.budget_bytes // 1024) if cfg.budget_bytes is not None else -1,
        feasible=enc["feasible"],
        raw_kib=enc["raw_bytes"] / 1024.0,
        basis_kib=enc["basis_only_bytes"] / 1024.0,
        zip_kib=enc["zip_bytes"] / 1024.0,
        k_top_392=sps[0].k_top,
        k_minor_392=sps[0].k_minor,
        side_392=enc["sides_per_scale"][0],
        cols_392=enc["cols_per_scale"][0],
        k_top_784=sps[1].k_top,
        k_minor_784=sps[1].k_minor,
        side_784=enc["sides_per_scale"][1],
        cols_784=enc["cols_per_scale"][1],
        top_used_any=int("top" in enc["sides_per_scale"]),
        minor_used_any=int("minor" in enc["sides_per_scale"]),
        rank_deficient_any=int(any(d["rank_deficient"] for d in ld["diagnostics"])),
        sin_theta_max=max(sin_vals) if sin_vals else None,
        aupro_05_pct=100.0 * met["aupro_05"],
        aupro_30_pct=100.0 * met["aupro_30"],
        pixel_ap_pct=100.0 * met["pixel_ap"],
        image_auroc_pct=(100.0 * met["image_auroc"]) if met["image_auroc"] is not None else None,
    )
    if extra:
        row.update(extra)
    return row


def _locked_blind_matrix() -> list[tuple[str, SubspaceCodecConfig]]:
    """Full pre-locked multi-cap evaluation matrix on shared blocks 5..8 features."""
    return [
        # Full-rank (H1 / H4)
        ("top_fp16_full", SubspaceCodecConfig("top", "fp16")),
        ("top_int8_full", SubspaceCodecConfig("top", "int8")),
        ("adaptive_int8_full", SubspaceCodecConfig("adaptive", "int8")),
        ("adaptive_int4_raw_full", SubspaceCodecConfig("adaptive", "int4_raw")),
        ("adaptive_int4_dct_full", SubspaceCodecConfig("adaptive", "int4_dct")),
        # 256 KiB (Primary H2)
        ("top_int8_256k", SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024)),
        ("adaptive_int8_256k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024)),
        ("adaptive_int4_dct_256k", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=256 * 1024)),
        # 128 KiB
        ("top_int8_128k", SubspaceCodecConfig("top", "int8", budget_bytes=128 * 1024)),
        ("adaptive_int8_128k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=128 * 1024)),
        ("adaptive_int4_raw_128k", SubspaceCodecConfig("adaptive", "int4_raw", budget_bytes=128 * 1024)),
        ("adaptive_int4_dct_128k", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=128 * 1024)),
        # 64 KiB (Ultra-compact pre-locked contrast: DCT4 vs adaptive-INT8 & Raw-INT4)
        ("top_int8_64k", SubspaceCodecConfig("top", "int8", budget_bytes=64 * 1024)),
        ("adaptive_int8_64k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=64 * 1024)),
        ("adaptive_int4_raw_64k", SubspaceCodecConfig("adaptive", "int4_raw", budget_bytes=64 * 1024)),
        ("adaptive_int4_dct_64k", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=64 * 1024)),
    ]


LOCKED_BLIND_CONTRASTS: list[tuple[str, str, str]] = [
    ("H1_adaptive_int8_vs_top_int8_full", "adaptive_int8_full", "top_int8_full"),
    ("H1_adaptive_int8_vs_top_fp16_full", "adaptive_int8_full", "top_fp16_full"),
    ("H2_256k_adaptive_int8_vs_top_int8", "adaptive_int8_256k", "top_int8_256k"),
    ("H2_128k_adaptive_int8_vs_top_int8", "adaptive_int8_128k", "top_int8_128k"),
    ("H2_64k_adaptive_int8_vs_top_int8", "adaptive_int8_64k", "top_int8_64k"),
    ("H4_full_dct_int4_vs_raw_int4", "adaptive_int4_dct_full", "adaptive_int4_raw_full"),
    ("H4_full_dct_int4_vs_top_fp16", "adaptive_int4_dct_full", "top_fp16_full"),
    ("H4_128k_dct_int4_vs_top_int8", "adaptive_int4_dct_128k", "top_int8_128k"),
    ("H4_128k_dct_int4_vs_raw_int4", "adaptive_int4_dct_128k", "adaptive_int4_raw_128k"),
    ("H4_64k_dct_int4_vs_adaptive_int8", "adaptive_int4_dct_64k", "adaptive_int8_64k"),
    ("H4_64k_dct_int4_vs_raw_int4", "adaptive_int4_dct_64k", "adaptive_int4_raw_64k"),
]

# Pre-locked MVTec AD 2 server submission priority list (ordered by scientific priority)
AD2_SUBMISSION_MODELS: tuple[str, ...] = (
    "adaptive_int8_256k",     # Priority 1A: Primary H2 method @ 256 KiB
    "top_int8_256k",          # Priority 1B: Primary H2 matched baseline @ 256 KiB
    "adaptive_int4_dct_full", # Priority 2:  v3-DCT4 full-rank (<= 191 KiB)
    "adaptive_int4_dct_64k",  # Priority 3:  Ultra-compact 64 KiB operating point
)


def _run_dataset_bootstrap(
    dataset_label: str,
    maps_dir: Path,
    categories: list[str],
    contrasts: list[tuple[str, str, str]],
    *,
    n_resamples: int = 10_000,
    subset_name: str = "all",
) -> list[dict]:
    results = []
    for cname, m_a, m_b in contrasts:
        items = []
        for cat in categories:
            npz_p = maps_dir / f"{dataset_label}__{cat}__{subset_name}.npz"
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as z:
                validate_npz_mask_geometry(z, dataset_label, npz_p)
                if m_a not in z or m_b not in z:
                    continue
                item = {
                    "category": cat,
                    "masks": z["masks"].astype(bool),
                    "maps_a": z[m_a].astype(np.float32),
                    "maps_b": z[m_b].astype(np.float32),
                }
                if "valid_loc" in z:
                    item["valid_loc"] = z["valid_loc"].astype(bool)
                elif "labels" in z:
                    item["labels"] = z["labels"].astype(np.int64)
                items.append(item)
        if not items:
            continue
        boot = paired_image_bootstrap(items, n_resamples=n_resamples, fpr_cap=0.05, seed=0)
        lo, hi = boot["macro_ci95_low_pp"], boot["macro_ci95_high_pp"]
        results.append({
            "dataset": dataset_label,
            "subset": subset_name,
            "contrast": cname,
            "model_a": m_a,
            "model_b": m_b,
            "n_categories": len(items),
            "delta_mean_pp": boot["macro_delta_mean_pp"],
            "ci95_low_pp": lo,
            "ci95_high_pp": hi,
            "verdict_050pp": _verdict_050(lo, hi),
        })
    return results


def _generate_qualitative_heatmaps(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    enc_b14: torch.nn.Module,
    device: torch.device,
) -> None:
    """Save appendix_heatmaps.png with normal-quantile-calibrated shared scale across models on MVTec + VisA."""
    print("\n=== [Stage 3D] Qualitative Heatmaps (Normal-Calibrated Shared Scale) ===", flush=True)
    examples = [("mvtec_ad", "bottle"), ("mvtec_ad", "cable"), ("visa", "candle"), ("visa", "pcb3")]
    model_specs = [
        ("top-FP16\n(full)", SubspaceCodecConfig("top", "fp16")),
        ("top-INT8\n(256 KiB)", SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024)),
        ("B+ INT8\n(256 KiB)", SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024)),
        ("v3-DCT4\n(64 KiB)", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=64 * 1024)),
    ]

    fig, axes = plt.subplots(len(examples), 2 + len(model_specs), figsize=(15, 10.4), dpi=150)
    for row_i, (ds, cat) in enumerate(examples):
        pp = DATASET_SOURCES[ds]["preprocessing"]
        sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds, preprocessing=pp)
        tmp_mm = Path("/content/tmp_hm_mm") / f"{ds}__{cat}"
        if tmp_mm.exists():
            shutil.rmtree(tmp_mm, ignore_errors=True)
        bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
        cal_paths = sp["splits"].get("calibration", {}).get("paths", [])[:32]
        if not cal_paths:
            cal_paths = sp["splits"]["build"]["paths"][:32]
        cf = extract_single_pass_features(cal_paths, enc_b14, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "cal")
        # Pick 1 anomalous image with a moderate-sized defect
        def_idxs = [i for i, y in enumerate(sp["labels"]) if y == 1 and sp["masks"][i].any()]
        pick = def_idxs[len(def_idxs) // 2] if def_idxs else 0
        pick_path = sp["splits"]["test"]["paths"][pick]
        tf = extract_single_pass_features([pick_path], enc_b14, device, pp, batch_size=1, include_v1_v2=False)
        sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]

        z_maps_list = []
        for _, cfg in model_specs:
            e = encode_class_bank(sps, cfg)
            ld = load_class_bank(e["payload"], device, compute_diagnostics=False)
            _, mp_cal = score_multiscale_bank([cf["sub_392"], cf["sub_784"]], ld, device)
            _, mp_test = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
            z_map = calibrate_heatmap_by_normal_quantiles(mp_test[0].cpu().numpy(), mp_cal.cpu().numpy())
            z_maps_list.append(z_map)

        vmin = 0.0
        vmax = shared_calibrated_vmax(z_maps_list)
        gt_mask = np.asarray(sp["masks"][pick], dtype=bool)
        tiny_defect = gt_mask.any() and float(gt_mask.mean()) < 0.0025
        if tiny_defect:
            ys, xs = np.where(gt_mask)
            cy, cx = float(ys.mean()), float(xs.mean())

        with Image.open(pick_path) as im:
            rgb = np.asarray(preprocess_pil_image(im.convert("RGB"), (224, 224), pp))
        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_ylabel(f"{ds}\n{cat}\n[0, {vmax:.1f}z]", fontsize=8.5, fontweight="bold")
        axes[row_i, 1].imshow(gt_mask, cmap="gray")
        if row_i == 0:
            axes[row_i, 0].set_title("Input", fontsize=9, fontweight="bold")
            axes[row_i, 1].set_title("GT Mask", fontsize=9, fontweight="bold")

        for col_i, ((lbl, _), z_np) in enumerate(zip(model_specs, z_maps_list, strict=True)):
            ax = axes[row_i, 2 + col_i]
            ax.imshow(z_np, cmap="inferno", vmin=vmin, vmax=vmax)
            if gt_mask.any():
                ax.contour(gt_mask.astype(np.float32), levels=[0.5], colors=["#00FFAA"], linewidths=0.85)
                if tiny_defect:
                    ax.add_patch(plt.Circle((cx, cy), radius=14.0, fill=False, edgecolor="#00FFAA", linestyle="--", linewidth=0.9))
            if row_i == 0:
                ax.set_title(lbl, fontsize=9, fontweight="bold")

        for c in range(2 + len(model_specs)):
            axes[row_i, c].set_xticks([])
            axes[row_i, c].set_yticks([])

        del bf, cf, tf
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()

    fig.suptitle(
        "Normal-Calibrated Qualitative Heatmaps: z = (s - q50_cal) / (q99_cal - q50_cal)  [z=1.0 = 1% normal pixel FPR; cyan = GT]",
        fontsize=9.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    plt.savefig(drive_out / "appendix_heatmaps.png")
    plt.close(fig)


def run_stage3(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    *,
    skip_profile: bool = False,
) -> None:
    device = torch.device("cuda:0")
    ckpt = AtomicDriveCheckpoint(drive_out / "checkpoints")

    # 3A: N_build sensitivity (16 / 64 / 128 x 3 shuffles) for locked operating points on MVTec + VisA (B/14)
    print("\n=== [Stage 3A] N_build Sensitivity (16/64/128 x 3 shuffles, blocks 5..8) ===", flush=True)
    enc_b14 = load_dinov2_encoder("b14", device, max_block=8)
    nbuild_models = [
        ("top_int8_full", SubspaceCodecConfig("top", "int8")),
        ("adaptive_int8_full", SubspaceCodecConfig("adaptive", "int8")),
        ("adaptive_int4_dct_full", SubspaceCodecConfig("adaptive", "int4_dct")),
        ("top_int8_256k", SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024)),
        ("adaptive_int8_256k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024)),
        ("adaptive_int8_64k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=64 * 1024)),
        ("adaptive_int4_dct_64k", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=64 * 1024)),
    ]
    nbuild_rows: list[dict] = []
    for ds in ("mvtec_ad", "visa"):
        pp = DATASET_SOURCES[ds]["preprocessing"]
        for cat in DATASET_SOURCES[ds]["categories"]:
            uid = f"stage3_nbuild_v2/{ds}__{cat}"
            kspec = {"ds": ds, "cat": cat, "v": 2}
            if pp != "full-frame":
                kspec["mask_preprocessing"] = pp
            cached = ckpt.load(uid, kspec)
            if cached is not None:
                nbuild_rows.extend(cached)
                continue
            print(f"  [3A N_build] {ds}/{cat}...", flush=True)
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds, preprocessing=pp)
            tmp_mm = Path("/content/tmp_s3a_mm") / f"{ds}__{cat}"
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
            tf = extract_single_pass_features(sp["splits"]["test"]["paths"], enc_b14, device, pp, batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "test")
            vloc = sp["valid_loc"]
            ev = ExtendedLocalization(sp["masks"][vloc] if not vloc.all() else sp["masks"]).on_device(device)
            cat_rows = []
            for seed in (0, 1, 2):
                subs = nested_subsample_indices(len(sp["splits"]["build"]["paths"]), (128, 64, 16), seed=seed)
                for nb in (16, 64, 128):
                    idx = torch.as_tensor(subs[nb], dtype=torch.long)
                    sps = [
                        fit_pca_spectrum(bf["sub_392"].index_select(0, idx), device=device),
                        fit_pca_spectrum(bf["sub_784"].index_select(0, idx), device=device),
                    ]
                    for mname, cfg in nbuild_models:
                        e = encode_class_bank(sps, cfg)
                        ld = load_class_bank(e["payload"], device, compute_diagnostics=False)
                        sc, mp = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
                        met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
                        cat_rows.append(dict(
                            dataset=ds, category=cat, seed=seed, n_build=nb, model=mname,
                            raw_kib=e["raw_bytes"] / 1024.0,
                            side_392=e["sides_per_scale"][0], side_784=e["sides_per_scale"][1],
                            aupro_05_pct=100.0 * met["aupro_05"],
                            image_auroc_pct=100.0 * met["image_auroc"],
                        ))
            ckpt.save(uid, kspec, cat_rows)
            nbuild_rows.extend(cat_rows)
            del bf, tf, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()
    write_csv(drive_out / "stage3_nbuild.csv", nbuild_rows)

    # 3B: L4 Batch-1 End-to-End Profiling (warm-up + sync + clean load breakdown + batch1 vs batch2 check)
    if skip_profile:
        print("\n=== [Stage 3B] Skipping L4 profiling (--skip-profile set) ===", flush=True)
    else:
        print("\n=== [Stage 3B] L4 Batch-1 Profiling (Warm-up + Load Breakdown + Batch1 vs Batch2) ===", flush=True)
        gpu_name = torch.cuda.get_device_name(0)
        prof_models = [
            ("top_fp16_full", SubspaceCodecConfig("top", "fp16")),
            ("top_int8_full", SubspaceCodecConfig("top", "int8")),
            ("adaptive_int8_full", SubspaceCodecConfig("adaptive", "int8")),
            ("adaptive_int8_256k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024)),
            ("top_int8_256k", SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024)),
            ("adaptive_int4_dct_full", SubspaceCodecConfig("adaptive", "int4_dct")),
            ("adaptive_int4_dct_64k", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=64 * 1024)),
        ]
        prof_rows: list[dict] = []
        for ds, cat in [("mvtec_ad", "bottle"), ("visa", "candle")]:
            pp = DATASET_SOURCES[ds]["preprocessing"]
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds, preprocessing=pp)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, pp, batch_size=4, include_v1_v2=False)
            sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
            tf392, tf784 = build_transform(392, pp), build_transform(784, pp)
            test_sample = sp["splits"]["test"]["paths"][:30]

            for mname, cfg in prof_models:
                e = encode_class_bank(sps, cfg)
                # Warm-up load 3x, then measure 10x median breakdown with compute_diagnostics=False
                for _ in range(3):
                    _ = load_class_bank(e["payload"], device, compute_diagnostics=False)
                bds = [load_class_bank(e["payload"], device, compute_diagnostics=False)["load_breakdown_ms"] for _ in range(10)]
                ld = load_class_bank(e["payload"], device, compute_diagnostics=False)

                @torch.no_grad()
                def infer_batch(img_ps: list[Path]):
                    xs392, xs784 = [], []
                    for p in img_ps:
                        with Image.open(p) as im:
                            rgb = im.convert("RGB")
                            xs392.append(tf392(rgb))
                            xs784.append(tf784(rgb))
                    x392 = torch.stack(xs392, dim=0).to(device, dtype=torch.float16)
                    x784 = torch.stack(xs784, dim=0).to(device, dtype=torch.float16)
                    t0 = sum(t.float() for t in enc_b14.forward_intermediates(x392, indices=[5, 6, 7, 8], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)) / 4.0
                    t1 = sum(t.float() for t in enc_b14.forward_intermediates(x784, indices=[5, 6, 7, 8], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True)) / 4.0
                    sc, mp = score_multiscale_bank([t0, t1], ld, device)
                    return sc.cpu(), mp.cpu()

                # Verify batch=1 vs batch=2 numerical consistency (0 NaN/Inf)
                sc1_a, mp1_a = infer_batch([test_sample[0]])
                sc1_b, mp1_b = infer_batch([test_sample[1]])
                sc2, mp2 = infer_batch(test_sample[:2])
                b12_diff = float(max(
                    (mp2[0] - mp1_a[0]).abs().max().item(),
                    (mp2[1] - mp1_b[0]).abs().max().item(),
                ))
                finite_ok = bool(torch.isfinite(mp2).all().item() and torch.isfinite(sc2).all().item())

                for p in test_sample[:5]:
                    infer_batch([p])
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                times = []
                for p in test_sample:
                    t_s = perf_counter()
                    infer_batch([p])
                    torch.cuda.synchronize(device)
                    times.append((perf_counter() - t_s) * 1000.0)

                prof_rows.append(dict(
                    gpu=gpu_name, dataset=ds, category=cat, model=mname,
                    raw_kib=e["raw_bytes"] / 1024.0, zip_kib=e["zip_bytes"] / 1024.0,
                    load_deserialize_ms=float(np.median([x["deserialize_ms"] for x in bds])),
                    load_dequant_dct_ms=float(np.median([x["dequant_dct_ms"] for x in bds])),
                    load_qr_ms=float(np.median([x["qr_ms"] for x in bds])),
                    load_total_ms=float(np.median([x["total_ms"] for x in bds])),
                    q_vram_kib=ld["q_vram_bytes"] / 1024.0,
                    e2e_p50_ms=float(np.median(times)),
                    e2e_p95_ms=float(np.percentile(times, 95)),
                    peak_vram_mib=torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                    batch1_vs_batch2_max_diff=b12_diff,
                    all_finite=int(finite_ok),
                ))
            del bf
            torch.cuda.empty_cache()
        write_csv(drive_out / "stage3_l4_profile.csv", prof_rows)

    # 3D: Qualitative Heatmaps (while B/14 is still loaded!)
    _generate_qualitative_heatmaps(drive_out, datasets_dir, manifests_dir, enc_b14, device)

    # 3C: Secondary backbone DINOv2-S/14 (D=384) — full + 256 / 128 / 64 KiB + explicit side switching logs
    print("\n=== [Stage 3C] Secondary Backbone DINOv2-S/14 (full + 256/128/64 KiB) ===", flush=True)
    del enc_b14
    torch.cuda.empty_cache()
    enc_s14 = load_dinov2_encoder("s14", device, max_block=8)
    s14_matrix = _locked_blind_matrix()
    s14_rows: list[dict] = []
    for ds in ("mvtec_ad", "visa"):
        pp = DATASET_SOURCES[ds]["preprocessing"]
        for cat in DATASET_SOURCES[ds]["categories"]:
            uid = f"stage3_s14_v2/{ds}__{cat}"
            kspec = {"ds": ds, "cat": cat, "arch": "s14", "v": 2}
            if pp != "full-frame":
                kspec["mask_preprocessing"] = pp
            cached = ckpt.load(uid, kspec)
            if cached is not None:
                s14_rows.extend(cached)
                continue
            print(f"  [3C S/14] {ds}/{cat}...", flush=True)
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds, preprocessing=pp)
            tmp_mm = Path("/content/tmp_s3c_mm") / f"{ds}__{cat}"
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_s14, device, pp, batch_size=8, include_v1_v2=False, memmap_dir=tmp_mm / "build")
            tf = extract_single_pass_features(sp["splits"]["test"]["paths"], enc_s14, device, pp, batch_size=8, include_v1_v2=False, memmap_dir=tmp_mm / "test")
            vloc = sp["valid_loc"]
            ev = ExtendedLocalization(sp["masks"][vloc] if not vloc.all() else sp["masks"]).on_device(device)
            sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
            cat_rows = []
            for mname, cfg in s14_matrix:
                e = encode_class_bank(sps, cfg)
                ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
                sc, mp = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
                met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
                cat_rows.append(_pack_eval_row(ds, cat, mname, cfg, sps, e, ld, met, extra={"arch": "s14"}))
            ckpt.save(uid, kspec, cat_rows)
            s14_rows.extend(cat_rows)
            del bf, tf, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()
    write_csv(drive_out / "stage3_s14.csv", s14_rows)
    del enc_s14
    torch.cuda.empty_cache()

    # Regenerate STAGE3_STAGE4_FINAL_REPORT.md so updated S/14 numbers appear without re-running Stage 4
    blind_boot_path = drive_out / "stage4_blind_bootstrap_verdicts.json"
    existing_blind_boots = (
        json.loads(blind_boot_path.read_text(encoding="utf-8"))
        if blind_boot_path.is_file()
        else []
    )
    _write_stage3_stage4_summary_report(drive_out, existing_blind_boots)
    print("[STAGE 3 COMPLETE]", flush=True)


def _check_or_prepare_stage4_lock(drive_out: Path, *, overwrite_lock: bool = False) -> tuple[bool, dict[str, str]]:
    """Guard against accidentally overwriting an existing Stage 4 lock manifest.

    Returns `(should_write_lock, current_code_hashes)`:
      - If no lock exists yet -> `(True, hashes)`
      - If lock exists with IDENTICAL `code_sha256` -> `(False, hashes)` (safe resume without mutating lock)
      - If lock exists with DIFFERENT `code_sha256` and `not overwrite_lock` -> raises `SystemExit`
      - If `overwrite_lock=True` -> backs up existing lock and returns `(True, hashes)`
    """
    lock_path = drive_out / "stage4_lock_manifest.json"
    code_hashes = _hash_package_code()
    if not lock_path.exists():
        return True, code_hashes

    try:
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
    except Exception:
        existing = {}
    if existing.get("code_sha256") == code_hashes and not overwrite_lock:
        print(
            f"[RESUME LOCK] Existing {lock_path.name} matches current code_sha256; preserving original lock untouched.",
            flush=True,
        )
        return False, code_hashes

    if not overwrite_lock:
        raise SystemExit(
            f"REFUSED TO OVERWRITE EXISTING LOCK: {lock_path} already exists with different code_sha256. "
            "Use --stage 3 for Dev/robustness re-runs, or pass --overwrite-lock only if intentionally re-locking Stage 4."
        )
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_p = drive_out / f"stage4_lock_manifest.backup_{ts}.json"
    shutil.copy2(lock_path, backup_p)
    print(f"[LOCK BACKUP] Preserved previous lock at {backup_p.name}", flush=True)
    return True, code_hashes


def run_stage4_blind(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    *,
    run_loco: bool = True,
    run_ad2: bool = True,
    n_bootstrap: int = 10_000,
    overwrite_lock: bool = False,
) -> None:
    should_write_lock, code_hashes = _check_or_prepare_stage4_lock(drive_out, overwrite_lock=overwrite_lock)

    device = torch.device("cuda:0")
    ckpt = AtomicDriveCheckpoint(drive_out / "checkpoints")
    blind_maps_dir = drive_out / "blind_maps_cache"
    blind_maps_dir.mkdir(parents=True, exist_ok=True)
    matrix = _locked_blind_matrix()

    # Sign & persist SHA-256 lock manifest BEFORE reading any blind dataset (unless resuming matching lock)!
    if should_write_lock:
        lock_doc = {
            "locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_version": PROTOCOL_VERSION,
            "locked_pipeline": {
                "backbone": "vit_base_patch14_reg4_dinov2.lvd142m",
                "scales": [392, 784],
                "blocks": [5, 6, 7, 8],
                "head_free": True,
                "alpha": None,
                "use_context": False,
                "global_mode": "none",
                "blur_ksize": 3,
                "blur_sigma": 4.0,
                "allocation_mode": "equal",
                "minor_strategy": "contiguous",
                "primary_method": "adaptive_int8_256k (and adaptive_int8_full for H1)",
                "ultra_compact_method": "adaptive_int4_dct_64k (and adaptive_int4_dct_full for H4)",
            },
            "locked_models": [m for m, _ in matrix],
            "locked_contrasts": [c[0] for c in LOCKED_BLIND_CONTRASTS],
            "ad2_submission_priority": list(AD2_SUBMISSION_MODELS),
            "ad2_threshold_rule": "99.5th percentile of validation/good continuous anomaly maps",
            "code_sha256": code_hashes,
        }
        lock_bytes = (json.dumps(lock_doc, indent=2) + "\n").encode("utf-8")
        lock_doc["lock_manifest_sha256"] = sha256(lock_bytes).hexdigest()
        (drive_out / "stage4_lock_manifest.json").write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
        print(f"[LOCKED] stage4_lock_manifest.json SHA-256 = {lock_doc['lock_manifest_sha256']}", flush=True)

    enc_b14 = load_dinov2_encoder("b14", device, max_block=9)
    all_blind_boots: list[dict] = []

    # 4A: BTAD (3 classes — re-check + missing legacy v1 baseline)
    print("\n=== [Stage 4A] BTAD Re-Check (3 classes, incl. missing v1 baseline) ===", flush=True)
    btad_dir = ensure_dataset("btad", datasets_dir, delete_archive=True)
    btad_rows: list[dict] = []
    for cat in DATASET_SOURCES["btad"]["categories"]:
        uid = f"stage4_btad_v2/{cat}"
        kspec = {"ds": "btad", "cat": cat, "v": 2}
        cached = ckpt.load(uid, kspec)
        if cached is not None:
            btad_rows.extend(cached)
            continue
        print(f"  [4A BTAD] {cat}...", flush=True)
        sp = load_locked_manifest_split(manifests_dir / "btad" / f"{cat}.json", btad_dir)
        tmp_mm = Path("/content/tmp_s4a_mm") / cat
        if tmp_mm.exists():
            shutil.rmtree(tmp_mm, ignore_errors=True)
        bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm / "build")
        cf = extract_single_pass_features(sp["splits"]["calibration"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm / "cal")
        tf = extract_single_pass_features(sp["splits"]["test"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm / "test")
        ev = ExtendedLocalization(sp["masks"]).on_device(device)

        cat_rows: list[dict] = []
        # Missing legacy baseline: v1 on BTAD
        sp_v1 = [fit_pca_spectrum(bf["v1_392"], device=device), fit_pca_spectrum(bf["v1_784"], device=device)]
        r_v1 = run_v3_system_ablation_variant(
            sp_v1, [bf["v1_392"], bf["v1_784"]], [cf["v1_392"], cf["v1_784"]], [tf["v1_392"], tf["v1_784"]],
            SubspaceCodecConfig("minor", "int8", minor_strategy="strided", budget_bytes=450 * 1024),
            device, alpha=0.25, use_context=True, use_blur=False, global_mode="deep_only",
            build_gd=bf["gd_v1"], cal_gd=cf["gd_v1"], test_gd=tf["gd_v1"], subtract_head_from_budget=True,
        )
        m_v1 = evaluate_predictions(sp["labels"], sp["masks"], r_v1["scores"], r_v1["maps"], device, evaluator=ev)
        cat_rows.append(dict(
            dataset="btad", category=cat, model="v1_btad", side_mode="minor", codec="int8", budget_kib=450,
            feasible=r_v1["feasible"], raw_kib=r_v1["raw_bytes"] / 1024.0, basis_kib=r_v1["basis_only_bytes"] / 1024.0,
            aupro_05_pct=100.0 * m_v1["aupro_05"], aupro_30_pct=100.0 * m_v1["aupro_30"],
            pixel_ap_pct=100.0 * m_v1["pixel_ap"], image_auroc_pct=100.0 * m_v1["image_auroc"],
        ))

        sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
        for mname, cfg in matrix:
            e = encode_class_bank(sps, cfg)
            ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
            sc, mp = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
            met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
            cat_rows.append(_pack_eval_row("btad", cat, mname, cfg, sps, e, ld, met))

        ckpt.save(uid, kspec, cat_rows)
        btad_rows.extend(cat_rows)
        del bf, cf, tf, ev
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()
    write_csv(drive_out / "stage4_btad.csv", btad_rows)

    # 4B: MPDD (6 metal parts classes — NEW holdout!)
    print("\n=== [Stage 4B] Blind Holdout MPDD (6 metal classes) ===", flush=True)
    mpdd_dir = ensure_dataset("mpdd", datasets_dir, delete_archive=True)
    mpdd_rows: list[dict] = []
    for cat in DATASET_SOURCES["mpdd"]["categories"]:
        uid = f"stage4_mpdd_v2/{cat}"
        kspec = {"ds": "mpdd", "cat": cat, "v": 2}
        npz_p = blind_maps_dir / f"mpdd__{cat}__all.npz"
        cached = ckpt.load(uid, kspec)
        if cached is not None and npz_p.is_file():
            mpdd_rows.extend(cached)
            continue
        print(f"  [4B MPDD] {cat}...", flush=True)
        sp = load_mpdd_split(mpdd_dir, cat, drive_out / "manifests_blind" / "mpdd")
        tmp_mm = Path("/content/tmp_s4b_mm") / cat
        if tmp_mm.exists():
            shutil.rmtree(tmp_mm, ignore_errors=True)
        bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
        tf = extract_single_pass_features(sp["splits"]["test"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "test")
        ev = ExtendedLocalization(sp["masks"]).on_device(device)
        sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]

        cat_rows = []
        saved_maps: dict[str, np.ndarray] = {
            "masks": sp["masks"].astype(np.uint8),
            "labels": sp["labels"].astype(np.int64),
            "valid_loc": sp["valid_loc"].astype(bool),
            "mask_geometry": np.asarray(expected_mask_geometry("mpdd")),
        }
        for mname, cfg in matrix:
            e = encode_class_bank(sps, cfg)
            ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
            sc, mp = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
            met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
            cat_rows.append(_pack_eval_row("mpdd", cat, mname, cfg, sps, e, ld, met))
            saved_maps[mname] = mp.detach().cpu().numpy().astype(np.float16)

        np.savez_compressed(npz_p, **saved_maps)
        ckpt.save(uid, kspec, cat_rows)
        mpdd_rows.extend(cat_rows)
        del bf, tf, ev
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()
    write_csv(drive_out / "stage4_mpdd.csv", mpdd_rows)
    all_blind_boots.extend(_run_dataset_bootstrap("mpdd", blind_maps_dir, DATASET_SOURCES["mpdd"]["categories"], LOCKED_BLIND_CONTRASTS, n_resamples=n_bootstrap, subset_name="all"))

    # 4C: MVTec LOCO AD (5 classes — NEW holdout, structural vs logical reported separately!)
    if run_loco:
        print("\n=== [Stage 4C] Blind Holdout MVTec LOCO AD (5 classes, Structural vs Logical) ===", flush=True)
        loco_dir = ensure_dataset("mvtec_loco", datasets_dir, delete_archive=True)
        loco_rows: list[dict] = []
        for cat in DATASET_SOURCES["mvtec_loco"]["categories"]:
            uid = f"stage4_loco_v2/{cat}"
            kspec = {"ds": "mvtec_loco", "cat": cat, "v": 2}
            npz_all = blind_maps_dir / f"mvtec_loco__{cat}__all.npz"
            npz_str = blind_maps_dir / f"mvtec_loco__{cat}__structural.npz"
            npz_log = blind_maps_dir / f"mvtec_loco__{cat}__logical.npz"
            cached = ckpt.load(uid, kspec)
            if cached is not None and npz_all.is_file() and npz_str.is_file() and npz_log.is_file():
                loco_rows.extend(cached)
                continue
            print(f"  [4C LOCO] {cat}...", flush=True)
            sp = load_mvtec_loco_split(loco_dir, cat)
            tmp_mm = Path("/content/tmp_s4c_mm") / cat
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
            tf = extract_single_pass_features(sp["splits"]["test"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "test")
            sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
            dtypes = np.asarray(sp["defect_types"])

            subsets = [
                ("all", np.ones(len(dtypes), dtype=bool), npz_all),
                ("structural", (dtypes == "good") | (dtypes == "structural_anomalies"), npz_str),
                ("logical", (dtypes == "good") | (dtypes == "logical_anomalies"), npz_log),
            ]
            evs = {sname: ExtendedLocalization(sp["masks"][km]).on_device(device) for sname, km, _ in subsets}
            saved_by_sub = {
                sname: {
                    "masks": sp["masks"][km].astype(np.uint8),
                    "labels": sp["labels"][km].astype(np.int64),
                    "valid_loc": sp["valid_loc"][km].astype(bool),
                    "mask_geometry": np.asarray(expected_mask_geometry("mvtec_loco")),
                }
                for sname, km, _ in subsets
            }
            cat_rows = []

            for mname, cfg in matrix:
                e = encode_class_bank(sps, cfg)
                ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
                sc, mp = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld, device)
                mp_cpu = mp.detach().cpu().numpy().astype(np.float16)
                for sname, km, _ in subsets:
                    idx_t = torch.as_tensor(km, device=device)
                    met = evaluate_predictions(sp["labels"][km], sp["masks"][km], sc[idx_t], mp[idx_t], device, evaluator=evs[sname])
                    cat_rows.append(_pack_eval_row("mvtec_loco", cat, mname, cfg, sps, e, ld, met, extra={"subset": sname}))
                    saved_by_sub[sname][mname] = mp_cpu[km]

            for sname, _, npz_p in subsets:
                np.savez_compressed(npz_p, **saved_by_sub[sname])
            ckpt.save(uid, kspec, cat_rows)
            loco_rows.extend(cat_rows)
            del bf, tf, evs
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()
        write_csv(drive_out / "stage4_loco.csv", loco_rows)
        for sname in ("all", "structural", "logical"):
            all_blind_boots.extend(_run_dataset_bootstrap("mvtec_loco", blind_maps_dir, DATASET_SOURCES["mvtec_loco"]["categories"], LOCKED_BLIND_CONTRASTS, n_resamples=n_bootstrap, subset_name=sname))

    # 4D: MVTec AD 2 (8 classes — PRIMARY blind: local test_public + locked priority TIFF exports)
    if run_ad2:
        print("\n=== [Stage 4D] Primary Blind MVTec AD 2 (8 classes) ===", flush=True)
        ad2_dir = ensure_dataset("mvtec_ad2", datasets_dir, delete_archive=True)
        ad2_rows: list[dict] = []
        sub_root = Path("/content/work/ad2_submissions")
        for cat in DATASET_SOURCES["mvtec_ad2"]["categories"]:
            uid = f"stage4_ad2_v2/{cat}"
            kspec = {"ds": "mvtec_ad2", "cat": cat, "v": 2}
            npz_p = blind_maps_dir / f"mvtec_ad2__{cat}__test_public.npz"
            # Note: also check that TIFF outputs exist if we want to skip
            tiffs_ready = all((sub_root / m / "anomaly_images" / cat / "test_private").is_dir() for m in AD2_SUBMISSION_MODELS)
            cached = ckpt.load(uid, kspec)
            if cached is not None and npz_p.is_file() and tiffs_ready:
                ad2_rows.extend(cached)
                continue
            print(f"  [4D AD2] {cat}...", flush=True)
            sp = load_mvtec_ad2_split(ad2_dir, cat)
            tmp_mm = Path("/content/tmp_s4d_mm") / cat
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "build")
            vf = extract_single_pass_features(sp["splits"]["calibration"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "val")
            pf = extract_single_pass_features(sp["splits"]["test_public"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "pub")
            pr_f = extract_single_pass_features(sp["splits"]["test_private"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "priv") if sp["splits"]["test_private"]["paths"] else None
            pm_f = extract_single_pass_features(sp["splits"]["test_private_mixed"]["paths"], enc_b14, device, "full-frame", batch_size=4, include_v1_v2=False, memmap_dir=tmp_mm / "priv_mix") if sp["splits"]["test_private_mixed"]["paths"] else None

            sps = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
            ev = ExtendedLocalization(sp["masks"]).on_device(device)
            cat_rows = []
            saved_maps = {
                "masks": sp["masks"].astype(np.uint8),
                "labels": sp["labels"].astype(np.int64),
                "valid_loc": sp["valid_loc"].astype(bool),
                "mask_geometry": np.asarray(expected_mask_geometry("mvtec_ad2")),
            }

            for mname, cfg in matrix:
                e = encode_class_bank(sps, cfg)
                ld = load_class_bank(e["payload"], device, true_bases=e["true_bases"])
                # Validation-derived threshold (99.5th percentile on good validation continuous maps)
                _, v_mp = score_multiscale_bank([vf["sub_392"], vf["sub_784"]], ld, device)
                thr = float(np.quantile(v_mp.detach().cpu().numpy().ravel(), 0.995))

                sc, mp = score_multiscale_bank([pf["sub_392"], pf["sub_784"]], ld, device)
                met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
                cat_rows.append(_pack_eval_row("mvtec_ad2", cat, mname, cfg, sps, e, ld, met, extra={"split": "test_public", "val_thr_995": thr}))
                saved_maps[mname] = mp.detach().cpu().numpy().astype(np.float16)

                if mname in AD2_SUBMISSION_MODELS:
                    for sname, sf in [("test_private", pr_f), ("test_private_mixed", pm_f)]:
                        if sf is None:
                            continue
                        _, s_mp = score_multiscale_bank([sf["sub_392"], sf["sub_784"]], ld, device)
                        export_mvtec_ad2_tiff_maps(
                            s_mp.cpu().numpy(),
                            sp["splits"][sname]["paths"],
                            sub_root / mname / "anomaly_images" / cat / sname,
                            binarize_threshold=thr,
                            bin_out_dir=sub_root / mname / "anomaly_images_thresholded" / cat / sname,
                        )

            np.savez_compressed(npz_p, **saved_maps)
            ckpt.save(uid, kspec, cat_rows)
            ad2_rows.extend(cat_rows)
            del bf, vf, pf, pr_f, pm_f, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()
        write_csv(drive_out / "stage4_ad2_public.csv", ad2_rows)
        all_blind_boots.extend(_run_dataset_bootstrap("mvtec_ad2", blind_maps_dir, DATASET_SOURCES["mvtec_ad2"]["categories"], LOCKED_BLIND_CONTRASTS, n_resamples=n_bootstrap, subset_name="test_public"))

        sub_manifest = {}
        for mname in AD2_SUBMISSION_MODELS:
            m_dir = sub_root / mname
            if m_dir.is_dir():
                tar_out = drive_out / f"mvtec_ad2_submission_{mname}.tar.gz"
                with tarfile.open(tar_out, "w:gz") as tf_out:
                    tf_out.add(m_dir, arcname=".")
                digest = sha256(tar_out.read_bytes()).hexdigest()
                sub_manifest[mname] = {"file": tar_out.name, "bytes": tar_out.stat().st_size, "sha256": digest}
                print(f"Packaged {tar_out.name} ({tar_out.stat().st_size / (1024**2):.1f} MiB, SHA-256: {digest[:16]}...)", flush=True)
        (drive_out / "stage4_ad2_submissions_sha256.json").write_text(json.dumps(sub_manifest, indent=2) + "\n", encoding="utf-8")

    (drive_out / "stage4_blind_bootstrap_verdicts.json").write_text(json.dumps(all_blind_boots, indent=2) + "\n", encoding="utf-8")
    _write_stage3_stage4_summary_report(drive_out, all_blind_boots)
    print("[STAGE 4 BLIND COMPLETE]", flush=True)


def _write_stage3_stage4_summary_report(drive_out: Path, blind_boots: list[dict]) -> None:
    lines = ["# STAGE 3 & STAGE 4 — FINAL BLIND & ROBUSTNESS SUMMARY", ""]

    def _summarize_csv(
        title: str,
        fn: str,
        group_col: str = "model",
        filter_col: str | None = None,
        filter_val: str | None = None,
        equal_dataset_macro: bool = False,
    ):
        p = drive_out / fn
        if not p.is_file():
            return
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if filter_col is not None:
            rows = [r for r in rows if r.get(filter_col) == filter_val]
        if not rows:
            return
        lines.extend([
            f"## {title}",
            "| Model | Raw KiB (Mean / Max) | Top-Side Used | AUPRO@0.05 (%) | Pixel AP (%) | Image AUROC (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])

        def _agg(sub_rows: list[dict], col: str) -> float:
            if not equal_dataset_macro or "dataset" not in sub_rows[0]:
                vals = [float(r[col]) for r in sub_rows if r.get(col) not in ("", None)]
                return float(np.mean(vals)) if vals else float("nan")
            ds_means = []
            for ds_k in list(dict.fromkeys(r["dataset"] for r in sub_rows)):
                vals = [float(r[col]) for r in sub_rows if r["dataset"] == ds_k and r.get(col) not in ("", None)]
                if vals:
                    ds_means.append(float(np.mean(vals)))
            return float(np.mean(ds_means)) if ds_means else float("nan")

        for m in list(dict.fromkeys(r[group_col] for r in rows)):
            sub = [r for r in rows if r[group_col] == m]
            rk_m = _agg(sub, "raw_kib")
            rk_x = np.max([float(r["raw_kib"]) for r in sub])
            tu = f"{int(sum(int(r['top_used_any']) for r in sub))}/{len(sub)}" if "top_used_any" in sub[0] and sub[0]["top_used_any"] != "" else "—"
            ap5 = _agg(sub, "aupro_05_pct")
            pap = _agg(sub, "pixel_ap_pct") if "pixel_ap_pct" in sub[0] and sub[0]["pixel_ap_pct"] != "" else float("nan")
            iau = _agg(sub, "image_auroc_pct")
            lines.append(f"| `{m}` | {rk_m:.1f} / {rk_x:.1f} | {tu} | **{ap5:.2f}%** | {pap:.2f}% | {iau:.2f}% |")
        lines.append("")

    _summarize_csv(
        "Stage 3C — Secondary Backbone DINOv2-S/14 (Equal-Dataset Macro: 0.5*MVTec + 0.5*VisA)",
        "stage3_s14.csv",
        equal_dataset_macro=True,
    )
    _summarize_csv("Stage 4A — BTAD Re-Check (3 classes, incl. v1)", "stage4_btad.csv")
    _summarize_csv("Stage 4B — Blind Holdout MPDD (6 metal classes)", "stage4_mpdd.csv")
    _summarize_csv("Stage 4C — Blind Holdout MVTec LOCO AD (All)", "stage4_loco.csv", filter_col="subset", filter_val="all")
    _summarize_csv("Stage 4C — Blind Holdout MVTec LOCO AD (Structural)", "stage4_loco.csv", filter_col="subset", filter_val="structural")
    _summarize_csv("Stage 4C — Blind Holdout MVTec LOCO AD (Logical)", "stage4_loco.csv", filter_col="subset", filter_val="logical")
    _summarize_csv("Stage 4D — Primary Blind MVTec AD 2 (test_public, 8 classes)", "stage4_ad2_public.csv")

    if blind_boots:
        lines.extend([
            "## Blind Paired Image-Cluster Bootstrap Verdicts (10,000 Resamples, Margin +-0.50 pp)",
            "| Dataset | Subset | Contrast | Delta (pp) | 95% CI (pp) | Verdict |",
            "| :--- | :---: | :--- | :---: | :---: | :---: |",
        ])
        for b in blind_boots:
            lines.append(
                f"| `{b['dataset']}` | `{b['subset']}` | `{b['contrast']}` | {b['delta_mean_pp']:+.3f} "
                f"| [{b['ci95_low_pp']:+.3f}, {b['ci95_high_pp']:+.3f}] | **{b['verdict_050pp']}** |"
            )
        lines.append("")

    report = "\n".join(lines) + "\n"
    (drive_out / "STAGE3_STAGE4_FINAL_REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve-v3-lock", action="store_true", help="Required guard after Stage 2 + Re-Audit review")
    ap.add_argument("--stage", choices=("3", "4", "both"), default="both")
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--skip-loco", action="store_true")
    ap.add_argument("--skip-ad2", action="store_true")
    ap.add_argument("--skip-profile", action="store_true", help="Skip Stage 3B L4 profiling (preserves existing stage3_l4_profile.csv)")
    ap.add_argument("--overwrite-lock", action="store_true", help="Explicitly allow overwriting an existing stage4_lock_manifest.json")
    # Backward-compatible optional flags (ignored since dual-codec locked matrix is fixed post-Stage-2)
    ap.add_argument("--v3-codec", default="int8", help="Deprecated/compat flag; dual-codec matrix is locked")
    ap.add_argument("--v3-budget-kib", type=int, default=256, help="Deprecated/compat flag; multi-cap matrix is locked")
    args = ap.parse_args()
    if not args.approve_v3_lock:
        raise SystemExit("BLOCKED BY SCIENTIFIC CHECKPOINT: Review STAGE2_CHECKPOINT_REPORT.md + STAGE1_BOOTSTRAP_REAUDIT.md then pass --approve-v3-lock.")
    # Fail fast BEFORE running Stage 3 if --stage both would collide with an existing Stage 4 lock!
    if args.stage in ("4", "both"):
        lock_path = args.drive_out / "stage4_lock_manifest.json"
        if lock_path.exists() and not args.overwrite_lock:
            try:
                existing_lock = json.loads(lock_path.read_text(encoding="utf-8"))
            except Exception:
                existing_lock = {}
            if existing_lock.get("code_sha256") != _hash_package_code():
                raise SystemExit(
                    f"REFUSED TO OVERWRITE EXISTING LOCK: {lock_path} already exists with different code_sha256. "
                    "Use --stage 3 for Dev/robustness re-runs, or pass --overwrite-lock only if intentionally re-locking Stage 4."
                )
    if args.stage in ("3", "both"):
        run_stage3(args.drive_out, args.datasets_dir, args.manifests_dir, skip_profile=args.skip_profile)
    if args.stage in ("4", "both"):
        run_stage4_blind(
            args.drive_out,
            args.datasets_dir,
            args.manifests_dir,
            run_loco=not args.skip_loco,
            run_ad2=not args.skip_ad2,
            n_bootstrap=args.bootstrap,
            overwrite_lock=args.overwrite_lock,
        )


if __name__ == "__main__":
    main()
