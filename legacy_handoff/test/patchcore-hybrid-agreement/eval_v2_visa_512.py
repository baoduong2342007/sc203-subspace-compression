"""Append locked Multiscale-Subspace v2 (s14 & b14, seed 0) rows to VisA 512x512 GT mask audit."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from predict import ROOT
from multiscale_subspace import (
    SIZES,
    V2_BLOCKS,
    Detector,
    features,
    features_v2_392,
    load_encoder,
    prepare_encoder,
    views,
)
from raw_scores import batches

SAVED_PATH = sys.path.copy()
BENCH_DIR = ROOT.parent / "sota-competitors-benchmark"
sys.path.append(str(BENCH_DIR))
from common import VISA_CATEGORIES, VISA_DIR, start_device  # noqa: E402
from patchcore_budget.datasets import load_manifest, resolve_dataset_path  # noqa: E402
from metrics_ext import ExtendedLocalization  # noqa: E402
sys.path[:] = SAVED_PATH

ENCODERS = ROOT / "models/encoders-subspace"
CSV_PATH = ROOT / "outputs/multiscale-ablations/visa_highres_mask_512.csv"


def image_batches(paths, sizes, preprocessing="full-frame", batch_size=2):
    for chunk in batches(paths, batch_size):
        yield [torch.stack(items) for items in zip(*(views(p, sizes, preprocessing) for p in chunk), strict=True)]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = start_device()

    existing = []
    if CSV_PATH.exists():
        with CSV_PATH.open(encoding="utf-8-sig") as f:
            existing = [
                r for r in csv.DictReader(f)
                if r["model"] not in ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-b14")
            ]

    s14_path = prepare_encoder(ENCODERS, arch="s14")
    enc_s14 = load_encoder(s14_path, device, hashlib.sha256(s14_path.read_bytes()).hexdigest(), arch="s14")
    b14_path = prepare_encoder(ENCODERS, arch="b14")
    enc_b14 = load_encoder(b14_path, device, hashlib.sha256(b14_path.read_bytes()).hexdigest(), arch="b14")

    new_rows = []
    for cat in VISA_CATEGORIES:
        print(f"[512px v2 Audit] visa/{cat}", flush=True)
        manifest = load_manifest(VISA_DIR / "manifests" / f"{cat}.json")
        raw_root = VISA_DIR / "raw"
        test_recs = [r for r in manifest["records"] if r["split"] == "test"]
        test_paths = [resolve_dataset_path(raw_root, r["path"]) for r in test_recs]

        masks_512 = np.zeros((len(test_recs), 512, 512), dtype=bool)
        for idx, rec in enumerate(test_recs):
            if rec["label"]:
                mp = resolve_dataset_path(raw_root, rec["mask"])
                with Image.open(mp) as img:
                    masks_512[idx] = np.asarray(img.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 0

        areas = []
        for m in masks_512:
            if m.any():
                lbl, cnt = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))
                if cnt > 0:
                    areas.extend(np.bincount(lbl.ravel())[1:].tolist())
        areas_np = np.asarray(areas, dtype=np.int64)
        q25 = float(np.quantile(areas_np, 0.25))
        sm = areas_np[areas_np <= q25]
        stat_info = dict(
            regions_512=int(len(areas_np)),
            small_regions_512=int(len(sm)),
            q25_area_512=q25,
            median_small_area_512=float(np.median(sm)),
            px1_512=int((sm == 1).sum()),
            le4px_512=int((sm <= 4).sum()),
        )
        evaluator = ExtendedLocalization(masks_512).on_device(device)

        for mdl_name, folder, enc, bs in [
            ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-s14", enc_s14, 4),
            ("multiscale-subspace-v2-b14", "multiscale-subspace-v2", enc_b14, 2),
        ]:
            det = Detector((ROOT / f"outputs/{folder}/seed0/{cat}/bank.zip").read_bytes(), device)
            maps = []
            for batch in image_batches(test_paths, SIZES, "full-frame", batch_size=bs):
                t0, gd, ed = features_v2_392(enc, batch[0], device)
                t1 = features(enc, batch[1], device, V2_BLOCKS)
                _, hm = det.score_features([t0, t1], global_desc=gd, early_desc=ed, out_size=(512, 512))
                maps.append(hm.cpu())
            res = evaluator.evaluate_device(torch.cat(maps).to(device=device, dtype=torch.float32))
            new_rows.append(dict(
                category=cat, model=mdl_name, **stat_info,
                small_aupro_05_pct=100 * res["small_aupro_05"],
                aupro_05_pct=100 * res["aupro_05"],
                aupro_30_pct=100 * res["aupro_30"],
                pixel_ap_pct=100 * res["pixel_ap"],
            ))
            del det, maps
        del evaluator, masks_512
        torch.cuda.empty_cache()

    all_rows = existing + new_rows
    fields = list(all_rows[0].keys())
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    for mdl in ("subspacead-b14-reg-ev99", "dinomaly-b14-reg4", "multiscale-subspace-s14", "multiscale-subspace-b14", "multiscale-subspace-v2-s14", "multiscale-subspace-v2-b14"):
        sub = [r for r in all_rows if r["model"] == mdl]
        if sub:
            print(f"{mdl:26s} | SmallPRO@5={np.mean([float(r['small_aupro_05_pct']) for r in sub]):.2f}% | PRO@30={np.mean([float(r['aupro_30_pct']) for r in sub]):.2f}% | PxAP={np.mean([float(r['pixel_ap_pct']) for r in sub]):.2f}%")


if __name__ == "__main__":
    main()
