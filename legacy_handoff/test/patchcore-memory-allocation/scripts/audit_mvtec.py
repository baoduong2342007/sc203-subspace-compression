"""Audit MVTec evaluator conventions and independent PIL mask preprocessing.

Optional dependencies: SciPy, scikit-learn, tifffile, Pillow, matplotlib.
Download the official evaluator separately; its source is never vendored here.
"""

import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from patchcore_budget.io import sha256, write_csv, write_json
from patchcore_budget.metrics import evaluate


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pil_crop(image, short_edge=256, crop=224, mask=False):
    """Independent implementation of the documented resize-short-edge/center crop."""
    width, height = image.size
    size = (
        (short_edge, int(short_edge * height / width))
        if width <= height
        else (int(short_edge * width / height), short_edge)
    )
    image = image.resize(size, Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
    left, top = int(round((size[0] - crop) / 2)), int(round((size[1] - crop) / 2))
    return image.crop((left, top, left + crop, top + crop))


def audit_masks(root, cache):
    with np.load(cache / "test.npz", allow_pickle=False) as archive:
        ids, masks, labels = archive["image_ids"], archive["masks"], archive["labels"]
        metadata = json.loads(str(archive["metadata_json"].item()))
    extractor = metadata["extractor"]
    checked, empty_anomalies = 0, []
    for image_id, cached, label in zip(ids, masks, labels, strict=True):
        path = root / str(image_id)
        with Image.open(path) as image:
            source_size = image.size
        if label:
            mask_path = (
                path.parents[2] / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
            )
            with Image.open(mask_path) as mask:
                if mask.size != source_size:
                    raise ValueError(f"Source image/mask sizes differ: {image_id}")
                expected = (
                    np.asarray(
                        pil_crop(
                            mask.convert("L"),
                            extractor["resize_short_edge"],
                            extractor["center_crop"],
                            mask=True,
                        )
                    )
                    > 0
                )
            if not expected.any():
                empty_anomalies.append(str(image_id))
        else:
            expected = np.zeros_like(cached, dtype=bool)
        if not np.array_equal(expected, cached):
            raise ValueError(f"Independent mask transform disagrees: {image_id}")
        checked += 1
    return {
        "category": metadata["category"],
        "images_checked": checked,
        "all_masks_match": True,
        "anomalous_images_empty_after_crop": empty_anomalies,
        "cache_sha256": sha256(cache / "test.npz"),
        "extractor": extractor,
    }


def failure_panel(path, root, output, extractor):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(path, allow_pickle=False) as saved:
        ids, scores, labels, maps, masks = (
            saved[k] for k in ("image_ids", "image_scores", "labels", "maps", "masks")
        )
    selected = []
    for label, title in ((0, "Highest scoring normal"), (1, "Lowest scoring anomaly")):
        indices = np.flatnonzero(labels == label)
        if len(indices):
            index = indices[
                np.argmax(scores[indices]) if label == 0 else np.argmin(scores[indices])
            ]
            selected.append((int(index), title))
    fig, axes = plt.subplots(len(selected), 3, figsize=(9, 3.2 * len(selected)), squeeze=False)
    records = []
    for row, (index, title) in enumerate(selected):
        with Image.open(root / str(ids[index])) as image:
            crop = pil_crop(
                image.convert("RGB"), extractor["resize_short_edge"], extractor["center_crop"]
            )
        axes[row, 0].imshow(crop)
        axes[row, 0].set_title(f"{title}\nscore={scores[index]:.3f}", fontsize=10)
        axes[row, 1].imshow(crop)
        if masks[index].any():
            axes[row, 1].contour(masks[index], levels=[0.5], colors=["#39e639"], linewidths=1)
        axes[row, 1].set_title("Ground-truth boundary", fontsize=10)
        axes[row, 2].imshow(crop)
        heat = axes[row, 2].imshow(maps[index], cmap="magma", alpha=0.65)
        fig.colorbar(heat, ax=axes[row, 2], fraction=0.046)
        axes[row, 2].set_title("Anomaly map\n(per-image scale)", fontsize=10)
        for axis in axes[row]:
            axis.axis("off")
        records.append(
            {
                "image_id": str(ids[index]),
                "image_score": float(scores[index]),
                "selection_rule": title,
            }
        )
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--caches", nargs="+", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    pro = load_module("mvtec_official_pro", args.reference / "pro_curve_util.py")
    util = load_module("mvtec_official_util", args.reference / "generic_util.py")
    roc = load_module("mvtec_official_roc", args.reference / "roc_curve_util.py")
    fixtures = load_module("metric_fixtures", Path(__file__).with_name("validate_metrics.py"))
    rows = []

    def compare(name, data):
        actual = evaluate(data["labels"], data["image_scores"], data["masks"], data["maps"])
        references = {}
        with contextlib.redirect_stdout(io.StringIO()):
            if actual["aupro_0_3"] is not None:
                fpr, overlap = pro.compute_pro(list(data["maps"]), list(data["masks"]))
                references["aupro_0_3"] = float(util.trapezoid(fpr, overlap, x_max=0.3) / 0.3)
            if actual["image_auroc"] is not None:
                fpr, tpr = roc.compute_classification_roc(
                    list(data["image_scores"]), float, list(data["labels"])
                )
                references["image_auroc"] = float(util.trapezoid(fpr, tpr))
            if actual["pixel_auroc"] is not None:
                references["pixel_auroc"] = float(
                    roc_auc_score(data["masks"].ravel(), data["maps"].ravel())
                )
        for metric, reference in references.items():
            error = abs(actual[metric] - reference)
            rows.append(
                {
                    "case": name,
                    "metric": metric,
                    "actual": actual[metric],
                    "reference": reference,
                    "absolute_error": error,
                    "passed": error <= 1e-6,
                }
            )

    for name, data in fixtures.fixtures():
        compare(name, data)
    alignments = [audit_masks(args.root, cache) for cache in args.caches]
    cache_by_category = {
        r["category"]: cache for r, cache in zip(alignments, args.caches, strict=True)
    }
    extractor_by_category = {r["category"]: r["extractor"] for r in alignments}
    panels = []
    for index, path in enumerate(args.predictions):
        with np.load(path, allow_pickle=False) as saved:
            data = {k: saved[k] for k in saved.files}
        fixtures.validate_prediction(data)
        category = str(data["image_ids"][0]).replace("\\", "/").split("/")[0]
        with np.load(cache_by_category[category] / "test.npz", allow_pickle=False) as cache:
            for field, cached_field in (
                ("image_ids", "image_ids"),
                ("labels", "labels"),
                ("masks", "masks"),
            ):
                if not np.array_equal(data[field], cache[cached_field]):
                    raise ValueError(f"Prediction {field} disagrees with audited cache: {path}")
        compare(f"saved_{index}_{path.stem}", data)
        panels.append(
            {
                "prediction": str(path.resolve()),
                "sha256": sha256(path),
                "examples": failure_panel(
                    path,
                    args.root,
                    args.out / f"alignment_{index}.png",
                    extractor_by_category[category],
                ),
            }
        )
        print(f"Audited {path}", flush=True)
    write_csv(args.out / "metric_comparisons.csv", rows)
    result = {
        "audit_script_sha256": sha256(Path(__file__)),
        "local_metrics_sha256": sha256(
            Path(__file__).resolve().parents[1] / "src/patchcore_budget/metrics.py"
        ),
        "passed": all(r["passed"] for r in rows),
        "checks": len(rows),
        "max_absolute_error": max(r["absolute_error"] for r in rows),
        "tolerance": 1e-6,
        "tolerance_reason": "Official PRO FPR coordinates use float32; local evaluator uses float64",
        "reference_version": "MVTec AD evaluation 1.0; downloaded separately, source unchanged",
        "reference_hashes": {
            name: sha256(args.reference / name)
            for name in ("pro_curve_util.py", "generic_util.py", "roc_curve_util.py")
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "Pillow", "matplotlib", "tifffile")
        },
        "alignments": alignments,
        "panels": panels,
        "scope": "Same cropped masks/maps for numerical comparison; not full original-resolution official CLI or upstream detector reproduction",
    }
    write_json(args.out / "summary.json", result)
    print(json.dumps({k: result[k] for k in ("passed", "checks", "max_absolute_error")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
