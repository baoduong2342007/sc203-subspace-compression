"""Harmonize existing Hybrid models and legacy baselines under the exact 10-metric protocol."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import (
    CATEGORIES,
    ENCODERS_DIR,
    HYBRID_DIR,
    ROOT,
    TEST_ROOT,
    evaluate_predictions,
    load_kolektor_split,
    load_mvtec_split,
    save_json,
    start_device,
)

# Import Hybrid inference helpers (after common.setup_project_paths)
import sys

for extra in (HYBRID_DIR, HYBRID_DIR / "src" / "advanced"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from advanced import (  # noqa: E402
    HEADS,
    Predictor,
    compact_wrn_embeddings,
    encode_dino,
    encode_tensors,
    encoders,
)
from fast_inference import ordered_prefetch  # noqa: E402
from metrics_ext import ExtendedLocalization  # noqa: E402
from raw_scores import batches, full_frame_views, views  # noqa: E402
from search_50 import TrialPredictor, extra_components, fuse, scorer_components  # noqa: E402

OUT_DIR = ROOT / "outputs" / "harmonized"


def extract_hybrid_test_features(paths: list[Path], encoder: tuple, device: torch.device, preprocess_fn):
    """Extract 4-head test features once per category for exact bit-identical scoring."""
    wrn, dino = encoder
    feats = {h: [] for h in HEADS}
    dino_raw_mid, dino_raw_deep = [], []

    def prepare(batch):
        lows, highs = zip(*(preprocess_fn(p) for p in batch), strict=True)
        return torch.stack(lows), torch.stack(highs)

    for low, high in ordered_prefetch(batches(paths, 4), prepare, workers=3):
        fine, coarse = compact_wrn_embeddings(encode_tensors(low, wrn, device, True))
        mid, deep = encode_dino(high, dino, device)
        feats["fine"].append(fine.cpu())
        feats["coarse"].append(coarse.cpu())
        feats["mid"].append(mid.cpu())
        feats["deep"].append(deep.cpu())
    return {h: torch.cat(feats[h], dim=0) for h in HEADS}


def score_hybrid_predictor(model: Predictor, feats: dict[str, torch.Tensor], device: torch.device, n_imgs: int):
    grids = {"fine": 56 * 56, "coarse": 28 * 28, "mid": 28 * 28, "deep": 28 * 28}
    raw = {}
    for head in model.heads:
        per_img = grids[head]
        parts = []
        for s in range(0, n_imgs, 16):
            e = min(n_imgs, s + 16)
            sl = feats[head][s * per_img : e * per_img].to(device=device, dtype=torch.float32)
            parts.append(model.raw_head(head, sl))
        raw[head] = torch.cat(parts, dim=0)
    if isinstance(model, TrialPredictor):
        additional_parts = {h: [] for h in (model.foundation.active if model.foundation is not None else ())}
        if model.foundation is not None:
            per_img = 28 * 28
            for s in range(0, n_imgs, 16):
                e = min(n_imgs, s + 16)
                m_sl = feats["mid"][s * per_img : e * per_img].to(device=device, dtype=torch.float32)
                d_sl = feats["deep"][s * per_img : e * per_img].to(device=device, dtype=torch.float32)
                add = model.foundation.scores(m_sl, d_sl)
                for k, v in add.items():
                    additional_parts[k].append(v)
        images, maps = scorer_components(model, raw, (224, 224))
        for k, v_list in additional_parts.items():
            rows = torch.cat(v_list, dim=0)
            images[k], maps[k] = extra_components(rows, model.parameters[k], (224, 224))
        return fuse(model.policy, images, maps)
    return model.predict(raw, (224, 224))


def eval_saved_mvtec_hybrids(device: torch.device, encoder: tuple) -> list[dict]:
    models = {
        "hybrid-agreement-compact": lambda c: HYBRID_DIR / "models" / "banks-compact" / f"{c}.zip",
        "compact__fine-context": lambda c: HYBRID_DIR / "outputs" / "search-50" / "final-banks" / "compact__fine-context" / f"{c}.zip",
        "mix-dino": lambda c: HYBRID_DIR / "outputs" / "ensemble" / "banks" / "mix-dino" / f"{c}.zip",
        "mix-all": lambda c: HYBRID_DIR / "outputs" / "ensemble" / "banks" / "mix-all" / f"{c}.zip",
    }
    rows = []
    for cat in CATEGORIES:
        split = load_mvtec_split(cat)
        test_paths = split["splits"]["test"]["paths"]
        n_imgs = len(test_paths)
        evaluator = ExtendedLocalization(split["masks"]).on_device(device)
        feats = extract_hybrid_test_features(test_paths, encoder, device, views)

        for name, path_fn in models.items():
            bank_path = path_fn(cat)
            payload = bank_path.read_bytes()
            is_trial = name == "compact__fine-context"
            model = TrialPredictor(payload, device) if is_trial else Predictor(payload, "hybrid-agreement", device)
            img_scores, maps = score_hybrid_predictor(model, feats, device, n_imgs)
            metrics = evaluate_predictions(split["labels"], split["masks"], img_scores, maps, device, evaluator)
            rows.append({
                "dataset": "mvtec_ad",
                "model": name,
                "category": cat,
                "seed": 0,
                "manifest_sha256": split["manifest_sha256"],
                "test_images": n_imgs,
                "artifact_bytes": len(payload),
                "backbone_bytes": 52418000,  # WRN50 L1-L2 + DINOv2-S/14 FP16 (49.99 MiB)
                "build_seconds": None,
                **metrics,
            })
            del model, img_scores, maps
        del feats, evaluator
        torch.cuda.empty_cache()
        print(f"[MVTec Hybrids] {cat} done", flush=True)
    return rows


def eval_saved_kolektor_hybrids(device: torch.device, encoder: tuple) -> list[dict]:
    split = load_kolektor_split()
    test_paths = split["splits"]["test"]["paths"]
    n_imgs = len(test_paths)
    evaluator = ExtendedLocalization(split["masks"]).on_device(device)
    feats = extract_hybrid_test_features(test_paths, encoder, device, full_frame_views)

    banks_dir = HYBRID_DIR / "outputs" / "kolektor-sdd2" / "transfer" / "banks"
    specs = [
        ("hybrid-compact-mid", "hybrid-compact-mid", False),
        ("hybrid-agreement-compact", "hybrid-agreement", False),
        ("mix-dino", "hybrid-agreement", False),
        ("mix-all", "hybrid-agreement", False),
        ("mix-coarse-dino__spatial-retrieval", "hybrid-agreement", True),
        ("mix-coarse-dino__retrieval-plus-subspace", "hybrid-agreement", True),
    ]
    rows = []
    for name, method_name, is_trial in specs:
        bank_path = banks_dir / f"{name}.zip"
        payload = bank_path.read_bytes()
        model = TrialPredictor(payload, device) if is_trial else Predictor(payload, method_name, device)
        img_scores, maps = score_hybrid_predictor(model, feats, device, n_imgs)
        metrics = evaluate_predictions(split["labels"], split["masks"], img_scores, maps, device, evaluator)
        rows.append({
            "dataset": "kolektor_sdd2",
            "model": name,
            "category": "kolektor",
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": n_imgs,
            "artifact_bytes": len(payload),
            "backbone_bytes": 52418000,
            "build_seconds": None,
            **metrics,
        })
        del model, img_scores, maps
    print("[KolektorSDD2 Hybrids] done", flush=True)
    return rows


def export_cgmix_and_legacy() -> tuple[list[dict], list[dict]]:
    """Collect CG-Mix 10-metric rows (5 seeds) and prior external baselines."""
    cgmix_rows = []
    main_csv = TEST_ROOT / "cg-mix-experiment" / "outputs" / "main_runs.csv"
    fp32_csv = TEST_ROOT / "cg-mix-experiment" / "outputs" / "fp32_runs.csv"
    for csv_path, tag_map in (
        (main_csv, {"B": "cg-mix-b", "B+C": "cg-mix-b+c", "B+C+D": "cg-mix-b+c+d"}),
        (fp32_csv, {"FP32_full": "cg-mix-fp32-full"}),
    ):
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["config"] not in tag_map:
                    continue
                cgmix_rows.append({
                    "dataset": "mvtec_ad",
                    "model": tag_map[r["config"]],
                    "category": r["category"],
                    "seed": int(r["seed"]),
                    "manifest_sha256": r["manifest_sha256"],
                    "test_images": int(r["images_test"]),
                    "artifact_bytes": int(r["archive_bytes"]),
                    "backbone_bytes": 52418000,
                    "build_seconds": float(r["build_seconds"]),
                    "image_auroc": float(r["image_auroc"]),
                    "image_ap": float(r["image_ap"]),
                    "small_aupro_05": float(r["small_aupro_05"]),
                    "small_aupro_10": float(r["small_aupro_10"]),
                    "small_aupro_30": float(r["small_aupro_30"]),
                    "aupro_05": float(r["aupro_05"]),
                    "aupro_10": float(r["aupro_10"]),
                    "aupro_30": float(r["aupro_30"]),
                    "pixel_auroc": float(r["pixel_auroc"]),
                    "pixel_ap": float(r["pixel_ap"]),
                })

    legacy_rows = []
    all_q_csv = HYBRID_DIR / "reports" / "results" / "all-quality.csv"
    keep_methods = {
        "amazon-fp32-10pct", "amazon-fp32-1pct", "anomalib-original",
        "lite-pca32-original", "mh-streaming-original", "softpatch-original",
        "mobilenet-original", "anomalydino-original", "aso-paper", "pq-paper",
        "hybrid-compact-mid", "hybrid-agreement",
    }
    with all_q_csv.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["method"] not in keep_methods:
                continue
            legacy_rows.append({
                "dataset": "mvtec_ad",
                "model": r["method"],
                "category": r["category"],
                "seed": int(r["seed"]),
                "manifest_sha256": r["manifest_sha256"],
                "test_images": int(r["test_images"]),
                "artifact_bytes": float(r["artifact_bytes"]),
                "image_auroc": float(r["image_auroc"]),
                "small_aupro_05": float(r["small_aupro_05"]),
                "aupro_05": float(r["aupro_05"]),
                "aupro_30": float(r["aupro_30"]),
            })
    return cgmix_rows, legacy_rows


def main():
    t0 = perf_counter()
    with torch.inference_mode():
        device = start_device()
        encoder = encoders("hybrid-agreement", device, ENCODERS_DIR, low_memory=True)
        mvtec_rows = eval_saved_mvtec_hybrids(device, encoder)
        kolektor_rows = eval_saved_kolektor_hybrids(device, encoder)
    cgmix_rows, legacy_rows = export_cgmix_and_legacy()

    save_json(OUT_DIR / "mvtec_hybrids_10metrics.json", mvtec_rows)
    save_json(OUT_DIR / "kolektor_hybrids_10metrics.json", kolektor_rows)
    save_json(OUT_DIR / "mvtec_cgmix_10metrics.json", cgmix_rows)
    save_json(OUT_DIR / "mvtec_legacy_4metrics.json", legacy_rows)

    print("\n=== MVTec AD Harmonized Hybrids (Seed 0 Macro) ===")
    for m in ("hybrid-agreement-compact", "compact__fine-context", "mix-dino", "mix-all"):
        sub = [r for r in mvtec_rows if r["model"] == m]
        print(
            f"{m:28s} | I-AUROC={100*np.mean([x['image_auroc'] for x in sub]):.2f}% "
            f"| Small PRO@5={100*np.mean([x['small_aupro_05'] for x in sub]):.2f}% "
            f"| PRO@5={100*np.mean([x['aupro_05'] for x in sub]):.2f}% "
            f"| PRO@30={100*np.mean([x['aupro_30'] for x in sub]):.2f}% "
            f"| PxAP={100*np.mean([x['pixel_ap'] for x in sub]):.2f}% "
            f"| KiB={np.mean([x['artifact_bytes']/1024 for x in sub]):.2f}"
        )
    print("\n=== KolektorSDD2 Harmonized Hybrids (Seed 0) ===")
    for r in kolektor_rows:
        print(
            f"{r['model']:42s} | I-AUROC={100*r['image_auroc']:.2f}% "
            f"| Small PRO@5={100*r['small_aupro_05']:.2f}% "
            f"| PRO@30={100*r['aupro_30']:.2f}% "
            f"| PxAP={100*r['pixel_ap']:.2f}% "
            f"| KiB={r['artifact_bytes']/1024:.2f}"
        )
    print(f"\nCompleted in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
