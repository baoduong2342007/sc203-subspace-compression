"""Main CG-Mix 4-bit PatchCore experiment runner (MVTec AD + optional VisA)."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import stats as sp_stats
import torch

from cg_mix import (
    CONFIGS,
    HEAD_SPECS,
    RECIPE_NAME,
    assemble_zip_archive,
    build_fp32_full_pool_scorers,
    build_normal_pool,
    compute_pool_coverage,
    compute_scale,
    extract_split_features,
    fit_centroids,
    pack_head_bank,
    score_head_batched,
    select_coreset,
)
from advanced import HEADS, Predictor, encoders, predict_compact
from benchmark import measure
from experiment import array_save, start_device
from metrics_ext import ExtendedLocalization, binary_auroc_and_ap
from patchcore_budget.datasets import load_manifest, resolve_dataset_path
from patchcore_budget.io import sha256
from raw_scores import full_frame_views, views
from summarize import CATEGORIES

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "mvtec_ad"
DEFAULT_CACHE = ROOT.parent / "patchcore-compression" / "cache"
DEFAULT_ENCODERS = ROOT.parent / "patchcore-hybrid-agreement" / "models" / "encoders"
MIB = 1024 * 1024

SWEEP_RATIOS = {
    "0": {"wrn": (0, 512), "dino": (0, 768)},
    "1_8": {"wrn": (64, 448), "dino": (96, 672)},
    "1_4": {"wrn": (128, 384), "dino": (192, 576)},
    "1_3": {"wrn": (170, 342), "dino": (256, 512)},  # Note: 171/341 also even total 512; 170/342 = 33.2%
    "1_2": {"wrn": (256, 256), "dino": (384, 384)},
    "default": {"wrn": (128, 384), "dino": (256, 512)},
}
# Exact 1/3 integer rounding: 512/3 = 170.67 -> 171, R=341 (sum=512, even).
SWEEP_RATIOS["1_3"] = {"wrn": (171, 341), "dino": (256, 512)}


def load_category_split(cache_dir: Path, data_dir: Path, category: str):
    manifest_path = cache_dir / f"{category}.json"
    manifest = load_manifest(manifest_path)
    fingerprint = sha256(manifest_path)
    records = manifest["records"]
    splits = {}
    for split in ("build", "calibration", "test"):
        sub = [r for r in records if r["split"] == split]
        splits[split] = {
            "paths": [resolve_dataset_path(data_dir, r["path"]) for r in sub],
            "ids": [r["image_id"] for r in sub],
        }
    with np.load(cache_dir / category / "test.npz", allow_pickle=False) as test_npz:
        labels = test_npz["labels"]
        masks = test_npz["masks"]
        npz_ids = test_npz["image_ids"].tolist()
        if npz_ids != splits["test"]["ids"]:
            raise ValueError(f"Mask cache image ordering differs for {category}")
    return fingerprint, splits, labels, masks


def evaluate_predictor(
    payload: bytes,
    cal_feats: dict[str, torch.Tensor],
    test_feats: dict[str, torch.Tensor],
    labels: np.ndarray,
    masks_shape: tuple[int, int],
    evaluator: ExtendedLocalization,
    device: torch.device,
) -> tuple[dict, np.ndarray, np.ndarray, dict[str, float]]:
    """Load Predictor from packed .zip, score calibration & test, return metrics + predictions."""
    model = Predictor(payload, RECIPE_NAME, device)
    cal_q95 = {}
    for head in HEADS:
        cal_raw = score_head_batched(model.scorers[head], head, cal_feats[head], device)
        cal_q95[head] = float(torch.quantile(cal_raw.reshape(-1), 0.95).item())

    test_raw = {head: score_head_batched(model.scorers[head], head, test_feats[head], device) for head in HEADS}
    img_scores_t, maps_t = model.predict(test_raw, masks_shape)
    img_scores_np = img_scores_t.detach().cpu().numpy().astype(np.float64)
    maps_np = maps_t.detach().cpu().numpy().astype(np.float32)

    img_auroc, img_ap = binary_auroc_and_ap(labels, img_scores_np)
    loc_metrics = evaluator.evaluate_device(maps_t)
    metrics = {
        "image_auroc": img_auroc,
        "image_ap": img_ap,
        **loc_metrics,
    }
    del model, test_raw, img_scores_t, maps_t
    return metrics, img_scores_np, maps_np, cal_q95


def compute_deviation(
    img_scores: np.ndarray,
    maps: np.ndarray,
    ref_scores: np.ndarray,
    ref_maps: np.ndarray,
) -> dict[str, float]:
    diff_img = img_scores - ref_scores
    diff_map = maps.astype(np.float64) - ref_maps.astype(np.float64)
    img_corr = float(np.corrcoef(img_scores, ref_scores)[0, 1]) if np.std(img_scores) > 0 and np.std(ref_scores) > 0 else 0.0
    return {
        "fp32_img_mae": float(np.mean(np.abs(diff_img))),
        "fp32_img_rmse": float(np.sqrt(np.mean(diff_img ** 2))),
        "fp32_img_corr": img_corr,
        "fp32_map_mae": float(np.mean(np.abs(diff_map))),
        "fp32_map_rmse": float(np.sqrt(np.mean(diff_map ** 2))),
    }


def run_single_config(
    config: str,
    pools: dict[str, torch.Tensor],
    scales: dict[str, torch.Tensor],
    centroids_map: dict[str, torch.Tensor] | None,
    head_kr: dict[str, tuple[int, int]],
    cal_feats: dict[str, torch.Tensor],
    test_feats: dict[str, torch.Tensor],
    labels: np.ndarray,
    masks_shape: tuple[int, int],
    evaluator: ExtendedLocalization,
    device: torch.device,
    seed: int,
    ref_scores: np.ndarray | None,
    ref_maps: np.ndarray | None,
) -> tuple[dict, bytes]:
    """Build one 4-bit bank configuration, measure build cost, evaluate quality and mechanism."""
    head_xz, head_raw_npz = {}, {}
    dup_counts = {}
    selected_ids_map = {}

    with measure(device) as build_mem:
        for head in HEADS:
            spec = HEAD_SPECS[head]
            K, R = head_kr[head]
            pool = pools[head]
            scale = scales[head]
            c_fp = centroids_map[head] if (centroids_map is not None and K > 0) else None
            sel_ids, _ = select_coreset(
                pool, c_fp, R, seed, config, scale, spec.unsigned, spec.metric
            )
            selected_ids_map[head] = sel_ids
            sel_patches = pool[sel_ids] if R > 0 else None
            raw_npz, xz_bytes, dup_cnt = pack_head_bank(
                head, c_fp, sel_patches, scale, spec.unsigned, cal_feats[head], device
            )
            head_xz[head] = xz_bytes
            head_raw_npz[head] = raw_npz
            dup_counts[head] = dup_cnt

        payload, _ = assemble_zip_archive(head_xz, head_raw_npz, cal_feats, device)

    # Coverage diagnostics using decoded bank from Predictor
    model_diag = Predictor(payload, RECIPE_NAME, device)
    cov_stats = {}
    for head in HEADS:
        spec = HEAD_SPECS[head]
        if head in ("fine", "coarse"):
            decoded_bank = model_diag.scorers[head].prepared.bank
            from compression import unpack_rows
            decoded_bank = unpack_rows(
                decoded_bank,
                model_diag.scorers[head].prepared.scale,
                model_diag.scorers[head].prepared.unsigned,
            )
        else:
            decoded_bank = model_diag.scorers[head].bank
        cov_stats[head] = compute_pool_coverage(pools[head], decoded_bank, spec.metric)
    del model_diag

    metrics, img_scores, maps, cal_q95 = evaluate_predictor(
        payload, cal_feats, test_feats, labels, masks_shape, evaluator, device
    )

    total_rows = sum(head_kr[h][0] + head_kr[h][1] for h in HEADS)
    total_dups = sum(dup_counts.values())
    row = {
        "config": config,
        "seed": seed,
        "archive_bytes": len(payload),
        "over_1mib": int(len(payload) > MIB),
        "total_rows": total_rows,
        "total_dup_codes": total_dups,
        "dup_rate": float(total_dups / max(total_rows, 1)),
        "dup_by_head": dup_counts,
        "head_xz_bytes": {h: len(head_xz[h]) for h in HEADS},
        "build_seconds": build_mem["seconds"],
        "build_vram_peak_bytes": build_mem.get("vram_peak_bytes", 0),
        "build_rss_peak_bytes": build_mem.get("rss_peak_bytes", 0),
        "cal_q95_1nn": cal_q95,
        "pool_coverage": cov_stats,
        **metrics,
    }
    if ref_scores is not None and ref_maps is not None:
        row.update(compute_deviation(img_scores, maps, ref_scores, ref_maps))
    return row, payload


def phase_main(args):
    device = start_device()
    encoder = encoders(RECIPE_NAME, device, args.encoders_dir, low_memory=True)
    head_kr = {h: (HEAD_SPECS[h].K, HEAD_SPECS[h].R) for h in HEADS}

    for category in args.categories:
        # Check if all seeds/configs/fp32 already done
        pending_seeds = []
        for seed in args.seeds:
            fp32_json = args.output / "fp32" / category / f"{seed}.json"
            cfg_jsons = [args.output / "main" / category / str(seed) / f"{c}.json" for c in CONFIGS]
            if not fp32_json.exists() or any(not p.exists() for p in cfg_jsons):
                pending_seeds.append(seed)
        if not pending_seeds:
            print(f"[SKIP] {category}: all seeds done", flush=True)
            continue

        t0 = perf_counter()
        fingerprint, splits, labels, masks = load_category_split(args.cache, args.data, category)
        evaluator = ExtendedLocalization(masks).on_device(device)
        cal_feats = extract_split_features(splits["calibration"]["paths"], encoder, device)
        test_feats = extract_split_features(splits["test"]["paths"], encoder, device)
        masks_shape = masks.shape[1:]

        for seed in pending_seeds:
            pools, pool_meta = build_normal_pool(
                splits["build"]["paths"], splits["build"]["ids"], encoder, device, seed
            )
            array_save(
                args.output / "pools" / f"{category}_seed{seed}.json",
                json.dumps(pool_meta).encode("utf-8"),
            )
            scales = {head: compute_scale(pools[head], HEAD_SPECS[head].unsigned) for head in HEADS}

            # FP32 full-pool reference
            fp32_json = args.output / "fp32" / category / f"{seed}.json"
            with measure(device) as fp32_mem:
                fp32_payload, _ = build_fp32_full_pool_scorers(pools, cal_feats, device)
            fp32_metrics, fp32_scores, fp32_maps, fp32_cal_q95 = evaluate_predictor(
                fp32_payload, cal_feats, test_feats, labels, masks_shape, evaluator, device
            )
            if not fp32_json.exists():
                raw_fp32_bytes = sum(int(pools[h].numel() * 4) for h in HEADS)
                fp32_row = {
                    "category": category,
                    "seed": seed,
                    "config": "FP32_full",
                    "manifest_sha256": fingerprint,
                    "images_test": len(labels),
                    "archive_bytes": len(fp32_payload),
                    "raw_fp32_bytes": raw_fp32_bytes,
                    "build_seconds": fp32_mem["seconds"],
                    "build_vram_peak_bytes": fp32_mem.get("vram_peak_bytes", 0),
                    "build_rss_peak_bytes": fp32_mem.get("rss_peak_bytes", 0),
                    "cal_q95_1nn": fp32_cal_q95,
                    **fp32_metrics,
                }
                array_save(fp32_json, json.dumps(fp32_row, indent=2).encode("utf-8"))
            # Save seed 0 FP32 zip for profiling
            if seed == 0:
                fp32_zip = args.output / "banks" / category / "0" / "FP32_full.zip"
                if not fp32_zip.exists():
                    array_save(fp32_zip, fp32_payload)
            del fp32_payload

            # Fit e-means centroids once per head for this (category, seed)
            centroids_map = {
                head: fit_centroids(pools[head], HEAD_SPECS[head].K, seed, ema=True)
                for head in HEADS
            }

            for config in CONFIGS:
                cfg_json = args.output / "main" / category / str(seed) / f"{config}.json"
                bank_zip = args.output / "banks" / category / str(seed) / f"{config}.zip"
                if cfg_json.exists() and bank_zip.exists():
                    continue
                row, payload = run_single_config(
                    config, pools, scales, centroids_map, head_kr,
                    cal_feats, test_feats, labels, masks_shape, evaluator, device, seed,
                    fp32_scores, fp32_maps,
                )
                row.update(category=category, manifest_sha256=fingerprint, images_test=len(labels))
                array_save(bank_zip, payload)
                array_save(cfg_json, json.dumps(row, indent=2).encode("utf-8"))

            del pools, centroids_map, fp32_scores, fp32_maps
            torch.cuda.empty_cache()

        del cal_feats, test_feats, evaluator
        torch.cuda.empty_cache()
        print(f"[DONE] {category} in {perf_counter() - t0:.1f}s", flush=True)


def phase_sweep(args):
    device = start_device()
    encoder = encoders(RECIPE_NAME, device, args.encoders_dir, low_memory=True)
    sweep_cats = [c for c in args.categories if c in ("grid", "screw")] or args.categories
    sweep_seeds = [s for s in args.seeds if s in (0, 1, 2)]

    for category in sweep_cats:
        fingerprint, splits, labels, masks = load_category_split(args.cache, args.data, category)
        evaluator = ExtendedLocalization(masks).on_device(device)
        cal_feats = extract_split_features(splits["calibration"]["paths"], encoder, device)
        test_feats = extract_split_features(splits["test"]["paths"], encoder, device)
        masks_shape = masks.shape[1:]

        for seed in sweep_seeds:
            pools, _ = build_normal_pool(
                splits["build"]["paths"], splits["build"]["ids"], encoder, device, seed
            )
            scales = {head: compute_scale(pools[head], HEAD_SPECS[head].unsigned) for head in HEADS}

            for ratio_tag, ratio_spec in SWEEP_RATIOS.items():
                head_kr = {
                    "fine": ratio_spec["wrn"],
                    "coarse": ratio_spec["wrn"],
                    "mid": ratio_spec["dino"],
                    "deep": ratio_spec["dino"],
                }
                k_wrn = ratio_spec["wrn"][0]
                centroids_map = None
                if k_wrn > 0:
                    centroids_map = {
                        head: fit_centroids(pools[head], head_kr[head][0], seed, ema=True)
                        for head in HEADS
                    }

                pairs = [("B", "coreset_fp"), ("B+C+D", "coreset_q")] if k_wrn == 0 else [("B", "B"), ("B+C+D", "B+C+D")]
                for label_cfg, exec_cfg in pairs:
                    dest = args.output / "sweep" / category / str(seed) / f"{ratio_tag}__{label_cfg}.json"
                    if dest.exists():
                        continue
                    row, _ = run_single_config(
                        exec_cfg, pools, scales, centroids_map, head_kr,
                        cal_feats, test_feats, labels, masks_shape, evaluator, device, seed,
                        None, None,
                    )
                    row.update(
                        category=category,
                        ratio_tag=ratio_tag,
                        label_config=label_cfg,
                        exec_config=exec_cfg,
                        wrn_k=head_kr["fine"][0],
                        wrn_r=head_kr["fine"][1],
                        dino_k=head_kr["mid"][0],
                        dino_r=head_kr["mid"][1],
                        manifest_sha256=fingerprint,
                    )
                    array_save(dest, json.dumps(row, indent=2).encode("utf-8"))

            del pools
            torch.cuda.empty_cache()
        del cal_feats, test_feats, evaluator
        torch.cuda.empty_cache()
        print(f"[SWEEP DONE] {category}", flush=True)


def profile_worker(args):
    device = start_device()
    category = args.categories[0]
    config = args.profile_config
    trial = args.profile_trial
    dest = args.output / "profile" / f"{category}__{config}__trial{trial}.json"
    if dest.exists():
        return

    _, splits, _, _ = load_category_split(args.cache, args.data, category)
    test_paths = splits["test"]["paths"]
    warmup_paths = [test_paths[i % len(test_paths)] for i in range(20)]
    measure_paths = [test_paths[i % len(test_paths)] for i in range(100)]

    bank_path = args.output / "banks" / category / "0" / f"{config}.zip"
    payload = bank_path.read_bytes()

    torch.cuda.empty_cache()
    encoder = encoders(RECIPE_NAME, device, args.encoders_dir, low_memory=True)
    enc_vram = torch.cuda.memory_allocated(device)
    model = Predictor(payload, RECIPE_NAME, device)
    bank_vram = torch.cuda.memory_allocated(device) - enc_vram

    for p in warmup_paths:
        predict_compact(p, model, *encoder, device)
    torch.cuda.synchronize(device)

    timings = []
    with measure(device) as mem:
        for p in measure_paths:
            t_start = perf_counter()
            predict_compact(p, model, *encoder, device)
            torch.cuda.synchronize(device)
            timings.append(1000.0 * (perf_counter() - t_start))

    total_ms = float(np.sum(timings))
    row = {
        "category": category,
        "config": config,
        "trial": trial,
        "backend": f"PyTorch {torch.__version__} CUDA ({torch.cuda.get_device_name(0)})",
        "archive_bytes": len(payload),
        "encoder_vram_bytes": enc_vram,
        "bank_vram_bytes": bank_vram,
        "p50_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_ms": float(np.mean(timings)),
        "throughput_ips": float(100.0 / (total_ms / 1000.0)),
        "infer_vram_peak_bytes": mem.get("vram_peak_bytes", 0),
        "infer_rss_peak_bytes": mem.get("rss_peak_bytes", 0),
    }
    array_save(dest, json.dumps(row, indent=2).encode("utf-8"))


def phase_profile(args):
    profile_cats = [c for c in args.categories if c in ("bottle", "grid", "screw")] or args.categories[:3]
    for category in profile_cats:
        for config in ("B", "B+C+D", "FP32_full"):
            for trial in range(3):
                dest = args.output / "profile" / f"{category}__{config}__trial{trial}.json"
                if dest.exists():
                    continue
                cmd = [
                    sys.executable,
                    __file__,
                    "--phase", "profile-worker",
                    "--data", str(args.data),
                    "--cache", str(args.cache),
                    "--encoders-dir", str(args.encoders_dir),
                    "--output", str(args.output),
                    "--categories", category,
                    "--profile-config", config,
                    "--profile-trial", str(trial),
                ]
                subprocess.run(cmd, check=True)
        print(f"[PROFILED] {category}", flush=True)


def save_flat_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    flat = []
    for r in rows:
        item = {}
        for k, v in r.items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(sv, dict):
                        for ssk, ssv in sv.items():
                            item[f"{k}_{sk}_{ssk}"] = ssv
                    else:
                        item[f"{k}_{sk}"] = sv
            else:
                item[k] = v
        flat.append(item)
    cols = list(dict.fromkeys(k for row in flat for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(flat)


def t_ci_95(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, mean
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    h = float(sp_stats.t.ppf(0.975, df=n - 1) * se)
    return mean - h, mean + h


def phase_report(args):
    main_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.output / "main").glob("*/*/*.json"))]
    fp32_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.output / "fp32").glob("*/*.json"))]
    sweep_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.output / "sweep").glob("*/*/*.json"))]
    prof_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.output / "profile").glob("*.json"))]

    save_flat_csv(args.output / "main_runs.csv", main_rows)
    save_flat_csv(args.output / "fp32_runs.csv", fp32_rows)
    save_flat_csv(args.output / "sweep_runs.csv", sweep_rows)
    save_flat_csv(args.output / "profile_runs.csv", prof_rows)

    all_rows = main_rows + fp32_rows
    by_cfg = {}
    for r in all_rows:
        by_cfg.setdefault(r["config"], {})[(r["category"], r["seed"])] = r

    cats_present = sorted({r["category"] for r in main_rows})
    seeds_present = sorted({r["seed"] for r in main_rows})

    quality_metrics = [
        ("small_aupro_05", "Small AU-PRO@5%"),
        ("small_aupro_10", "Small AU-PRO@10%"),
        ("small_aupro_30", "Small AU-PRO@30%"),
        ("aupro_05", "AU-PRO@5%"),
        ("aupro_10", "AU-PRO@10%"),
        ("aupro_30", "AU-PRO@30%"),
        ("pixel_auroc", "Pixel AUROC"),
        ("pixel_ap", "Pixel AP"),
        ("image_auroc", "Image AUROC"),
        ("image_ap", "Image AP"),
    ]

    lines = [
        "# Báo cáo kết quả thí nghiệm CG-Mix 4-bit PatchCore trên MVTec AD",
        "",
        f"- Số lớp MVTec AD: **{len(cats_present)}** | Số seed: **{len(seeds_present)}** ({seeds_present})",
        f"- Tổng lượt main 4-bit: **{len(main_rows)}** / 375 | Tổng lượt mốc FP32_full: **{len(fp32_rows)}** / 75",
        "- VisA 1cls (120 lượt): chưa chạy do chưa có bộ dữ liệu VisA trên ổ đĩa.",
        "",
        "## 1. Chất lượng tổng hợp (Macro theo 15 lớp, trung bình & độ lệch chuẩn qua 5 seed)",
        "",
        "| Config | " + " | ".join(label for _, label in quality_metrics) + " |",
        "|---|" + "|".join(["---:"] * len(quality_metrics)) + "|",
    ]

    for cfg in (*CONFIGS, "FP32_full"):
        grp = by_cfg.get(cfg, {})
        if not grp:
            continue
        cells = []
        for mkey, _ in quality_metrics:
            seed_macros = [
                np.mean([grp[(c, s)][mkey] for c in cats_present if (c, s) in grp])
                for s in seeds_present
            ]
            cells.append(f"{100*np.mean(seed_macros):.2f} ± {100*np.std(seed_macros, ddof=1 if len(seed_macros)>1 else 0):.2f}")
        lines.append(f"| **{cfg}** | " + " | ".join(cells) + " |")

    lines += ["", "### Kết quả từng seed (Small AU-PRO@5% macro theo 15 lớp, %)", ""]
    lines.append("| Config | " + " | ".join(f"Seed {s}" for s in seeds_present) + " | Mean ± Std |")
    lines.append("|---|" + "|".join(["---:"] * (len(seeds_present) + 1)) + "|")
    for cfg in (*CONFIGS, "FP32_full"):
        grp = by_cfg.get(cfg, {})
        if not grp:
            continue
        vals = [100 * np.mean([grp[(c, s)]["small_aupro_05"] for c in cats_present if (c, s) in grp]) for s in seeds_present]
        lines.append(
            f"| **{cfg}** | " + " | ".join(f"{v:.2f}" for v in vals)
            + f" | {np.mean(vals):.2f} ± {np.std(vals, ddof=1 if len(vals)>1 else 0):.2f} |"
        )

    lines += [
        "",
        "## 2. Các phép so sánh ghép cặp (Paired Comparisons, điểm phần trăm pp)",
        "",
        "| Phép so | Small AU-PRO@5% (pp) | CI 95% (15 lớp) | CI 95% (5 seed) | Thắng/Hòa/Thua (15 lớp) | AU-PRO@5% (pp) | Pixel AP (pp) | Image AUROC (pp) |",
        "|---|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    comparisons = [
        ("B+C+D", "B"),
        ("B+C", "B"),
        ("B+C+D", "B+C"),
        ("B+C+D", "B+D"),
        ("B+D", "B"),
        ("B+C", "T"),
        ("B+C+D", "FP32_full"),
    ]
    for a, b in comparisons:
        ga, gb = by_cfg.get(a, {}), by_cfg.get(b, {})
        if not ga or not gb:
            continue
        cat_diffs = np.array([
            100 * np.mean([ga[(c, s)]["small_aupro_05"] - gb[(c, s)]["small_aupro_05"] for s in seeds_present])
            for c in cats_present
        ])
        seed_diffs = np.array([
            100 * np.mean([ga[(c, s)]["small_aupro_05"] - gb[(c, s)]["small_aupro_05"] for c in cats_present])
            for s in seeds_present
        ])
        ci_cat = t_ci_95(cat_diffs)
        ci_seed = t_ci_95(seed_diffs)
        wins = int(np.sum(cat_diffs > 1e-9))
        ties = int(np.sum(np.abs(cat_diffs) <= 1e-9))
        losses = int(np.sum(cat_diffs < -1e-9))
        aupro05_d = 100 * np.mean([ga[(c, s)]["aupro_05"] - gb[(c, s)]["aupro_05"] for c in cats_present for s in seeds_present])
        pxap_d = 100 * np.mean([ga[(c, s)]["pixel_ap"] - gb[(c, s)]["pixel_ap"] for c in cats_present for s in seeds_present])
        img_d = 100 * np.mean([ga[(c, s)]["image_auroc"] - gb[(c, s)]["image_auroc"] for c in cats_present for s in seeds_present])
        lines.append(
            f"| **{a} − {b}** | {cat_diffs.mean():+.3f} | [{ci_cat[0]:+.3f}, {ci_cat[1]:+.3f}] | "
            f"[{ci_seed[0]:+.3f}, {ci_seed[1]:+.3f}] | {wins}/{ties}/{losses} | {aupro05_d:+.3f} | {pxap_d:+.3f} | {img_d:+.3f} |"
        )

    lines += [
        "",
        "## 3. Chi tiết Small AU-PRO@5% theo từng lớp (%, trung bình 5 seed)",
        "",
        "| Lớp | B | B+C | B+D | B+C+D | T | FP32_full | B+C+D − B (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cats_present:
        vals = {}
        for cfg in (*CONFIGS, "FP32_full"):
            grp = by_cfg.get(cfg, {})
            vals[cfg] = 100 * np.mean([grp[(c, s)]["small_aupro_05"] for s in seeds_present if (c, s) in grp])
        diff = vals["B+C+D"] - vals["B"]
        lines.append(
            f"| {c} | {vals['B']:.2f} | {vals['B+C']:.2f} | {vals['B+D']:.2f} | **{vals['B+C+D']:.2f}** | "
            f"{vals['T']:.2f} | {vals['FP32_full']:.2f} | {diff:+.2f} |"
        )

    lines += [
        "",
        "## 4. Chỉ số cơ chế, dung lượng & sai lệch so với FP32_full",
        "",
        "| Config | Archive (KiB) | >1 MiB | Dup codes (/2560) | Fine Cov Q95 | DINO Deep Cov Q95 | Cal Q95 Fine | Cal Q95 Deep | Img Score MAE vs FP32 | Map MAE vs FP32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS:
        rows_c = [r for r in main_rows if r["config"] == cfg]
        if not rows_c:
            continue
        arch_kib = np.mean([r["archive_bytes"] / 1024.0 for r in rows_c])
        over_cnt = sum(r["over_1mib"] for r in rows_c)
        dups = np.mean([r["total_dup_codes"] for r in rows_c])
        fcov = np.mean([r["pool_coverage"]["fine"]["pool_cov_q95"] for r in rows_c])
        dcov = np.mean([r["pool_coverage"]["deep"]["pool_cov_q95"] for r in rows_c])
        fcal = np.mean([r["cal_q95_1nn"]["fine"] for r in rows_c])
        dcal = np.mean([r["cal_q95_1nn"]["deep"] for r in rows_c])
        imae = np.mean([r["fp32_img_mae"] for r in rows_c])
        mmae = np.mean([r["fp32_map_mae"] for r in rows_c])
        lines.append(
            f"| **{cfg}** | {arch_kib:.2f} | {over_cnt}/{len(rows_c)} | {dups:.1f} ({100*dups/2560:.2f}%) | "
            f"{fcov:.4f} | {dcov:.4f} | {fcal:.4f} | {dcal:.4f} | {imae:.4f} | {mmae:.4f} |"
        )

    if sweep_rows:
        lines += [
            "",
            "## 5. Thăm dò ngân sách centroid K/M (MVTec grid & screw, seed 0–2)",
            "",
            "| Lớp | Tỷ lệ K/M | WRN (K/R) | DINO (K/R) | B Small AU-PRO@5% | B+C+D Small AU-PRO@5% | Δ (pp) | B+C+D Cal Q95 (fine/deep) | B+C+D KiB |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|",
        ]
        sw_idx = {(r["category"], r["ratio_tag"], r["label_config"], r["seed"]): r for r in sweep_rows}
        for c in sorted({r["category"] for r in sweep_rows}):
            for rtag in ("0", "1_8", "1_4", "1_3", "1_2", "default"):
                b_vals = [sw_idx[(c, rtag, "B", s)] for s in (0, 1, 2) if (c, rtag, "B", s) in sw_idx]
                d_vals = [sw_idx[(c, rtag, "B+C+D", s)] for s in (0, 1, 2) if (c, rtag, "B+C+D", s) in sw_idx]
                if not b_vals or not d_vals:
                    continue
                b_m = 100 * np.mean([x["small_aupro_05"] for x in b_vals])
                d_m = 100 * np.mean([x["small_aupro_05"] for x in d_vals])
                fc = np.mean([x["cal_q95_1nn"]["fine"] for x in d_vals])
                dc = np.mean([x["cal_q95_1nn"]["deep"] for x in d_vals])
                kib = np.mean([x["archive_bytes"] / 1024.0 for x in d_vals])
                x0 = d_vals[0]
                lines.append(
                    f"| {c} | {rtag} | {x0['wrn_k']}/{x0['wrn_r']} | {x0['dino_k']}/{x0['dino_r']} | "
                    f"{b_m:.2f} | {d_m:.2f} | {d_m - b_m:+.2f} | {fc:.3f} / {dc:.4f} | {kib:.1f} |"
                )

    if prof_rows:
        lines += [
            "",
            "## 6. Tài nguyên & độ trễ suy luận (3 tiến trình độc lập, batch 1, warm-up 20, đo 100 ảnh)",
            "",
            f"- Backend: `{prof_rows[0]['backend']}`",
            "",
            "| Lớp | Config | Archive (KiB) | Build time (s) | Build VRAM (MiB) | Infer p50 (ms) | Infer p95 (ms) | Throughput (img/s) | Infer VRAM (MiB) | Infer RAM (MiB) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        # Merge build metrics from seed 0
        seed0_lookup = {(r["category"], r["config"]): r for r in all_rows if r["seed"] == 0}
        for c in sorted({r["category"] for r in prof_rows}):
            for cfg in ("B", "B+C+D", "FP32_full"):
                sub = [r for r in prof_rows if r["category"] == c and r["config"] == cfg]
                if not sub:
                    continue
                b_info = seed0_lookup.get((c, cfg), {})
                lines.append(
                    f"| {c} | **{cfg}** | {sub[0]['archive_bytes']/1024:.1f} | "
                    f"{b_info.get('build_seconds', 0):.2f} | {b_info.get('build_vram_peak_bytes', 0)/MIB:.1f} | "
                    f"{np.mean([r['p50_ms'] for r in sub]):.2f} | {np.mean([r['p95_ms'] for r in sub]):.2f} | "
                    f"{np.mean([r['throughput_ips'] for r in sub]):.2f} | "
                    f"{np.mean([r['infer_vram_peak_bytes']/MIB for r in sub]):.1f} | "
                    f"{np.mean([r['infer_rss_peak_bytes']/MIB for r in sub]):.1f} |"
                )

    report_path = args.output / "REPORT.md"
    array_save(report_path, ("\n".join(lines) + "\n").encode("utf-8"))
    print(f"Saved report to {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("main", "sweep", "profile", "profile-worker", "report"), required=True)
    parser.add_argument("--dataset", choices=("mvtec", "visa"), default="mvtec")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--encoders-dir", type=Path, default=DEFAULT_ENCODERS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--profile-config", default="B+C+D")
    parser.add_argument("--profile-trial", type=int, default=0)
    args = parser.parse_args()

    if args.dataset == "visa":
        raise NotImplementedError("VisA 1cls dataset is not available on disk yet; pass MVTec AD paths or download VisA.")

    with torch.inference_mode():
        if args.phase == "main":
            phase_main(args)
        elif args.phase == "sweep":
            phase_sweep(args)
        elif args.phase == "profile":
            phase_profile(args)
        elif args.phase == "profile-worker":
            profile_worker(args)
        elif args.phase == "report":
            phase_report(args)


if __name__ == "__main__":
    main()
