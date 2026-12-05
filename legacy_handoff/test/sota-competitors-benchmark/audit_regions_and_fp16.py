"""Measure exact SubspaceAD-ev99 compressed FP16 .npz sizes and audit 224x224 vs raw mask region sizes across 28 classes."""

from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage
import timm
import torch

from common import (
    CATEGORIES as MVTEC_CATEGORIES,
    KOLEKTOR_DIR,
    MVTEC_CACHE,
    MVTEC_DATA,
    ROOT,
    VISA_CATEGORIES,
    VISA_DIR,
    load_kolektor_split,
    load_mvtec_split,
    load_visa_split,
    save_json,
    start_device,
)
from patchcore_budget.datasets import load_manifest
from run_training_free_sota import (
    extract_dinov2_tokens,
    fit_subspacead_pca,
    make_transform,
    serialized_npz_bytes,
)

OUT_DIR = ROOT / "outputs"


def audit_region_distributions() -> None:
    """Compare locked 224x224 masks vs original full-resolution ground-truth PNG masks."""
    kol_zip_path = KOLEKTOR_DIR / "KolektorSDD2.zip"
    kol_gt_entries = {}
    if kol_zip_path.exists():
        with ZipFile(kol_zip_path, "r") as zf:
            for name in zf.namelist():
                p = PurePosixPath(name)
                if p.suffix.lower() == ".png" and p.parent.name == "test" and p.stem.lower().endswith("_gt"):
                    kol_gt_entries[p.stem.lower().removesuffix("_gt")] = name

    rows = []
    struct = np.ones((3, 3), dtype=bool)

    def analyze_category(dataset: str, category: str, split: dict, raw_mask_loader) -> None:
        masks_224 = split["masks"].astype(bool)
        labels = split["labels"]
        bad_indices = [i for i, lbl in enumerate(labels) if int(lbl) == 1]

        areas_224 = []
        comp_per_img_224 = []
        for idx in bad_indices:
            reg, cnt = ndimage.label(masks_224[idx], structure=struct)
            comp_per_img_224.append(cnt)
            if cnt > 0:
                areas_224.extend(np.bincount(reg.ravel())[1:].tolist())

        areas_224_arr = np.asarray(areas_224, dtype=np.int64)
        q25 = float(np.quantile(areas_224_arr, 0.25))
        small_mask = areas_224_arr <= q25
        small_arr = areas_224_arr[small_mask]

        raw_areas = []
        comp_per_img_raw = []
        raw_masks = raw_mask_loader(split, bad_indices)
        for rm in raw_masks:
            reg, cnt = ndimage.label(rm, structure=struct)
            comp_per_img_raw.append(cnt)
            if cnt > 0:
                raw_areas.extend(np.bincount(reg.ravel())[1:].tolist())

        raw_arr = np.asarray(raw_areas, dtype=np.int64)
        imgs_frag = sum(1 for c2, cr in zip(comp_per_img_224, comp_per_img_raw, strict=True) if c2 > cr)
        extra_frag = sum(max(0, c2 - cr) for c2, cr in zip(comp_per_img_224, comp_per_img_raw, strict=True))
        lost_comp = sum(max(0, cr - c2) for c2, cr in zip(comp_per_img_224, comp_per_img_raw, strict=True))

        rows.append({
            "dataset": dataset,
            "category": category,
            "n_test_bad": len(bad_indices),
            "regions_224": int(len(areas_224_arr)),
            "q25_area_px": q25,
            "small_regions_224": int(len(small_arr)),
            "small_pct": 100.0 * len(small_arr) / len(areas_224_arr),
            "count_1px_224": int((small_arr == 1).sum()),
            "count_le4px_224": int((small_arr <= 4).sum()),
            "min_small_area_px": int(small_arr.min()),
            "median_small_area_px": float(np.median(small_arr)),
            "max_small_area_px": int(small_arr.max()),
            "median_all_area_px": float(np.median(areas_224_arr)),
            "max_all_area_px": int(areas_224_arr.max()),
            "raw_regions_total": int(len(raw_arr)),
            "raw_q25_area_px": float(np.quantile(raw_arr, 0.25)),
            "raw_count_1px": int((raw_arr == 1).sum()),
            "raw_count_le4px": int((raw_arr <= 4).sum()),
            "imgs_fragmented_by_nearest224": int(imgs_frag),
            "extra_fragments_from_nearest224": int(extra_frag),
            "components_lost_by_nearest224": int(lost_comp),
        })

    # 1. MVTec AD
    for cat in MVTEC_CATEGORIES:
        sp = load_mvtec_split(cat)
        manifest = load_manifest(MVTEC_CACHE / f"{cat}.json")
        test_recs = [r for r in manifest["records"] if r["split"] == "test"]

        def mv_raw(_sp, bad_idx, recs=test_recs):
            out = []
            for idx in bad_idx:
                with Image.open(MVTEC_DATA / recs[idx]["mask"]) as im:
                    out.append(np.asarray(im.convert("L")) > 0)
            return out

        analyze_category("mvtec_ad", cat, sp, mv_raw)

    # 2. VisA
    for cat in VISA_CATEGORIES:
        sp = load_visa_split(cat)
        manifest = load_manifest(VISA_DIR / "manifests" / f"{cat}.json")
        test_recs = [r for r in manifest["records"] if r["split"] == "test"]

        def visa_raw(_sp, bad_idx, recs=test_recs):
            out = []
            for idx in bad_idx:
                with Image.open(VISA_DIR / "raw" / recs[idx]["mask"]) as im:
                    out.append(np.asarray(im.convert("L")) > 0)
            return out

        analyze_category("visa", cat, sp, visa_raw)

    # 3. KolektorSDD2
    sp_k = load_kolektor_split()
    manifest_k = load_manifest(KOLEKTOR_DIR / "manifest.json")
    test_recs_k = [r for r in manifest_k["records"] if r["split"] == "test"]

    def kol_raw(_sp, bad_idx):
        out = []
        with ZipFile(kol_zip_path, "r") as zf:
            for idx in bad_idx:
                img_id = Path(test_recs_k[idx]["image_id"]).stem.lower()
                raw_bytes = zf.read(kol_gt_entries[img_id])
                with Image.open(BytesIO(raw_bytes)) as im:
                    out.append(np.asarray(im.convert("L")) > 0)
        return out

    analyze_category("kolektor_sdd2", "kolektor", sp_k, kol_raw)

    fields = list(rows[0].keys())
    with (OUT_DIR / "small_region_area_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {OUT_DIR / 'small_region_area_audit.csv'} ({len(rows)} categories)", flush=True)


def measure_subspacead_fp16_sizes() -> None:
    """Measure exact compressed FP16 .npz bytes for SubspaceAD-ev99 models across all 28 categories."""
    dest = OUT_DIR / "subspacead_fp16_measured_bytes.json"
    device = start_device()
    backbones = {}
    for timm_name in ("vit_small_patch14_reg4_dinov2.lvd142m", "vit_base_patch14_reg4_dinov2.lvd142m"):
        backbones[timm_name] = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True).eval().to(device)

    results = []
    datasets = (
        ("mvtec_ad", MVTEC_CATEGORIES, load_mvtec_split),
        ("visa", VISA_CATEGORIES, load_visa_split),
        ("kolektor_sdd2", ("kolektor",), lambda _c: load_kolektor_split()),
    )
    configs = (
        ("subspacead-s14-reg-ev99", "vit_small_patch14_reg4_dinov2.lvd142m"),
        ("subspacead-b14-reg-ev99", "vit_base_patch14_reg4_dinov2.lvd142m"),
    )
    with torch.inference_mode():
        for ds_name, cats, loader in datasets:
            is_mvtec = ds_name == "mvtec_ad"
            tf = make_transform((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
            for cat in cats:
                sp = loader(cat)
                for mdl_name, timm_name in configs:
                    bb = backbones[timm_name]
                    build_tok, _ = extract_dinov2_tokens(sp["splits"]["build"]["paths"], bb, tf, [5, 6, 7, 8], "mean", device, norm=False)
                    mu, comp, k_sel = fit_subspacead_pca(build_tok, 0.99, None, device)
                    fp32_bytes = serialized_npz_bytes(
                        {"mu": mu.cpu().numpy().astype(np.float32), "components": comp.cpu().numpy().astype(np.float32)},
                        compressed=True,
                    )
                    fp16_bytes = serialized_npz_bytes(
                        {"mu": mu.cpu().numpy().astype(np.float16), "components": comp.cpu().numpy().astype(np.float16)},
                        compressed=True,
                    )
                    results.append({
                        "dataset": ds_name,
                        "category": cat,
                        "model": mdl_name,
                        "k": int(k_sel),
                        "fp32_npz_bytes": int(fp32_bytes),
                        "fp16_npz_bytes": int(fp16_bytes),
                        "ratio_fp16_over_fp32": fp16_bytes / fp32_bytes,
                    })
                    del build_tok, mu, comp
                    torch.cuda.empty_cache()
            print(f"[SubspaceAD FP16 measured] {ds_name} done", flush=True)

    save_json(dest, results)
    print(f"Saved {dest} ({len(results)} records)", flush=True)


def main():
    audit_region_distributions()
    measure_subspacead_fp16_sizes()


if __name__ == "__main__":
    main()
