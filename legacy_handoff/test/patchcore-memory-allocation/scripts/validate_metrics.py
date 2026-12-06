"""Local CPU cross-checks; optional SciPy/sklearn are not project dependencies."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from patchcore_budget.maps import resize_map
from patchcore_budget.metrics import aupro, binary_auroc, evaluate

TOLERANCE = 1e-10
SEED = 2627
FIELDS = ("image_ids", "image_scores", "maps", "labels", "masks")


def reference_auroc(labels, scores):
    labels = np.asarray(labels).ravel()
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, np.asarray(scores).ravel()))


def reference_aupro(masks, maps):
    """Exhaustive binary decisions and direct region counts, for small arrays only.

    No production region labeling, sorting/cumulative weights or curve helpers
    are used. Integrate each segment explicitly, clipping it at FPR=0.3.
    """
    masks = np.asarray(masks, dtype=bool)
    background = ~masks
    regions = []
    for image, mask in enumerate(masks):
        components, count = ndimage.label(mask, structure=np.ones((3, 3)))
        regions.extend((image, components == k) for k in range(1, count + 1))
    if not regions or not background.any():
        return None
    points = [(0.0, 0.0)]
    for threshold in sorted(set(np.asarray(maps).ravel()), reverse=True):
        decisions = maps >= threshold
        fpr = float(np.count_nonzero(decisions & background) / background.sum())
        pro = float(
            np.mean(
                [
                    np.count_nonzero(decisions[image] & region) / region.sum()
                    for image, region in regions
                ]
            )
        )
        points.append((fpr, pro))
    area = 0.0
    for (left, lower), (right, upper) in zip(points, points[1:], strict=False):
        if right == left:
            continue
        endpoint = min(right, 0.3)
        height = lower + (upper - lower) * (endpoint - left) / (right - left)
        area += (endpoint - left) * (lower + height) / 2
        if right >= 0.3:
            break
    return area / 0.3


def validate_prediction(data):
    missing = set(FIELDS) - data.keys()
    if missing:
        raise ValueError(f"Missing prediction fields: {sorted(missing)}")
    ids, scores, maps, labels, masks = (np.asarray(data[k]) for k in FIELDS)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Labels must be nonempty [images]")
    n = len(labels)
    if ids.shape != (n,) or ids.dtype.kind not in "US" or len(set(ids.tolist())) != n:
        raise ValueError("Image IDs must be unique strings [images]")
    if any(not str(value).strip() for value in ids):
        raise ValueError("Image IDs must not be empty")
    if scores.shape != (n,):
        raise ValueError("Image scores must be [images]")
    if masks.ndim != 3 or masks.shape[0] != n or min(masks.shape) == 0:
        raise ValueError("Masks must be nonempty [images, height, width]")
    if maps.shape != masks.shape:
        raise ValueError("Map and mask shapes must match")
    if not np.isin(labels, [0, 1]).all() or not np.isin(masks, [0, 1]).all():
        raise ValueError("Labels and masks must be binary")
    if not np.isfinite(scores).all() or not np.isfinite(maps).all():
        raise ValueError("Scores and maps must be finite")
    if masks[labels == 0].any():
        raise ValueError("Normal image masks must be empty")


def prediction(masks, maps, scores=None):
    masks, maps = np.asarray(masks), np.asarray(maps, dtype=float)
    n = len(masks)
    return dict(
        zip(
            FIELDS,
            (
                np.array([f"image-{i}" for i in range(n)]),
                maps.max(axis=(1, 2)) if scores is None else np.asarray(scores),
                maps,
                masks.any(axis=(1, 2)).astype(int),
                masks,
            ),
            strict=True,
        )
    )


def fixtures():
    mask = np.array([[[0, 0], [0, 0]], [[1, 0], [0, 0]]])
    yield "perfect", prediction(mask, mask)
    yield "reversed", prediction(mask, 1 - mask, [1, 0])
    yield "ties", prediction(mask, np.ones_like(mask))
    yield "no_foreground", prediction(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)))
    yield "no_background", prediction(np.ones((2, 2, 2)), np.ones((2, 2, 2)))
    unequal = np.zeros((2, 5, 6), dtype=int)
    unequal[1, 0, 0] = 1
    unequal[1, 3, 3:6] = 1
    values = np.full(unequal.shape, 0.5)
    values[1, 0, 0], values[1, 3, 3:6] = 1, 0
    yield "unequal_regions", prediction(unequal, values)
    diagonal = unequal.copy()
    diagonal[1, 1, 1] = 1
    yield "diagonal_8_connectivity", prediction(diagonal, values)
    yield "separate_images", prediction(unequal[1:].repeat(2, axis=0), values)
    yield "fpr_boundary", prediction(mask, np.arange(8).reshape(2, 2, 2))
    # Three of ten background pixels rank above the sole foreground pixel.
    # PRO rises vertically at exactly FPR=0.3: the area through 0.3 is zero.
    yield (
        "vertical_at_fpr_limit",
        prediction(
            np.array([[[0] * 10 + [1]]]),
            np.array([[[10, 9, 8, 6, 5, 4, 3, 2, 1, 0, 7]]]),
        ),
    )
    rng = np.random.default_rng(SEED)
    for i in range(50):
        masks = (rng.random((3, 6, 7)) < rng.uniform(0.05, 0.7)).astype(int)
        masks[0] = 0
        masks[1, 0, 0] = 1
        maps = rng.integers(-3, 5, masks.shape) if i % 2 else rng.normal(size=masks.shape)
        yield f"random_{i:02d}", prediction(masks, maps, rng.normal(size=3))


def check(rows, case, metric, actual, reference):
    error = None if actual is None or reference is None else abs(actual - reference)
    passed = (actual is None and reference is None) or (
        error is not None and np.isfinite(error) and error <= TOLERANCE
    )
    rows.append(
        {
            "case": case,
            "metric": metric,
            "actual": actual,
            "reference": reference,
            "abs_error": error,
            "status": "pass" if passed else "fail",
            "reason": "",
        }
    )
    return passed


def check_case(name, data, rows, output):
    validate_prediction(data)
    actual = evaluate(data["labels"], data["image_scores"], data["masks"], data["maps"])
    refs = {
        "image_auroc": reference_auroc(data["labels"], data["image_scores"]),
        "pixel_auroc": reference_auroc(data["masks"], data["maps"]),
        "aupro_0_3": reference_aupro(data["masks"], data["maps"]),
    }
    passed = all([check(rows, name, key, actual[key], value) for key, value in refs.items()])
    if not passed:
        np.savez(output / f"failure_{name}.npz", **data)


def known_answers(rows):
    for name, scores, expected in (
        ("perfect", [0, 1], 1.0),
        ("reverse", [1, 0], 0.0),
        ("ties", [1, 1], 0.5),
    ):
        check(rows, f"known_{name}", "image_auroc", binary_auroc([0, 1], scores), expected)
    masks = np.array([[[1, 0], [0, 0]]])
    check(rows, "known_perfect", "aupro_0_3", aupro(masks, masks), 1.0)
    check(rows, "known_ties", "aupro_0_3", aupro(masks, np.ones_like(masks)), 0.15)
    expected = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    actual = resize_map(np.array([[0, 2], [4, 6]]), (3, 3))
    check(
        rows, "resize_bilinear_align_corners", "max_error", float(abs(actual - expected).max()), 0
    )


def metadata():
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[1],
        timeout=10,
    ).stdout.strip()
    return {
        "git_commit": commit,
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "scikit-learn")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": SEED,
        "random_fixtures": 50,
        "tolerance": TOLERANCE,
        "aupro": {"max_fpr": 0.3, "normalization": 0.3, "connectivity": 8},
        "scope": "synthetic software validation; not official-reference or real-pilot validation",
        "command": sys.argv,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Small NPZ only: exhaustive reference is slow"
    )
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Output must be a new or empty directory; previous results are preserved")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    info = metadata()
    try:
        known_answers(rows)
        for name, data in fixtures():
            check_case(name, data, rows, args.out)
        if args.predictions:
            info["prediction_path"] = str(args.predictions.resolve())
            info["prediction_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
            with np.load(args.predictions, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            check_case("saved_predictions", data, rows, args.out)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        rows.append(
            {
                "case": "input_or_validation",
                "metric": "error",
                "actual": None,
                "reference": None,
                "abs_error": None,
                "status": "fail",
                "reason": str(exc),
            }
        )
    failed = sum(row["status"] == "fail" for row in rows)
    info.update(status="failed" if failed else "passed", checks=len(rows), failed=failed)
    with (args.out / "comparisons.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out / "comparisons.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{info['status']}: {len(rows)} checks, {failed} failures; {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
