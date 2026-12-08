"""Paired image-cluster bootstrap for AUPRO@5% and Small-AUPRO@5% on saved maps (CPU only, no encoder needed).

Small regions are those with area <= Q25 of the class's region areas, fixed on the full test set exactly as in
ExtendedLocalization; only images are resampled. Background pixels are the same for both metrics.

    python exp_small_bootstrap.py A_TAG A_DIR B_TAG B_DIR --out result.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from sc203_bplus.metrics import _integrate_pro_batch

MARGIN_PP = 0.5


def protocol_verdict(low: float, high: float, margin: float = MARGIN_PP) -> str:
    """Decision rule locked in protocol_v3.json."""
    if low > margin:
        return "WIN"
    if high < -margin:
        return "LOSS"
    if low >= -margin and high <= margin:
        return "EQUIV"
    return "INCONCLUSIVE"


def _curves(masks: np.ndarray, maps: np.ndarray, fpr_cap: float, n_bins: int):
    """Per-image background counts and region overlaps for [all, small] regions on one threshold grid."""
    maps = np.asarray(maps, dtype=np.float64)
    bg = maps[~masks]
    q1 = max(0.0, 1.0 - 3.0 * fpr_cap)
    q2 = max(0.0, 1.0 - 8.0 * fpr_cap)
    q_parts = [np.linspace(q1, 1.0, n_bins)]
    if q1 > q2:
        q_parts.append(np.linspace(q2, q1, 128))
    if q2 > 0.0:
        q_parts.append(np.linspace(0.0, q2, 64))
    q = np.unique(np.concatenate(q_parts))
    thr = np.unique(np.r_[np.quantile(bg, q), maps.max(), maps.min()])[::-1]
    labelled = [ndimage.label(m, structure=np.ones((3, 3), dtype=bool)) for m in masks]
    areas = [np.bincount(lab.ravel(), minlength=n + 1)[1:] for lab, n in labelled]
    q25 = np.quantile(np.concatenate(areas), 0.25)

    def at_least(v: np.ndarray) -> np.ndarray:
        return v.size - np.searchsorted(np.sort(v), thr, side="left")

    n = len(masks)
    bg_counts, bg_total = np.zeros((n, len(thr))), np.zeros(n)
    overlap, count = np.zeros((2, n, len(thr))), np.zeros((2, n))
    for i, (lab, k) in enumerate(labelled):
        v = maps[i][~masks[i]]
        bg_counts[i], bg_total[i] = at_least(v), v.size
        for r in range(1, k + 1):
            o = at_least(maps[i][lab == r]) / areas[i][r - 1]
            for row in ((0, 1) if areas[i][r - 1] <= q25 else (0,)):
                overlap[row, i] += o
                count[row, i] += 1
    return bg_counts, bg_total, overlap, count


def category_deltas(masks, maps_a, maps_b, rng, *, n_resamples=10_000, fpr_cap=0.05, n_bins=512):
    """Return (point, samples): A-B in pp, shapes (2,) and (2, n_resamples); row 0 = AUPRO, row 1 = Small-AUPRO."""
    masks = np.asarray(masks, dtype=bool)
    n = len(masks)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=n_resamples)]).astype(np.float64)
    values = []
    for maps in (maps_a, maps_b):
        bg, tot, ov, cnt = _curves(masks, maps, fpr_cap, n_bins)
        values.append(np.stack([_integrate_pro_batch(bg, tot, ov[r], cnt[r], weights, fpr_cap=fpr_cap) for r in (0, 1)]))
    delta = 100.0 * (values[0] - values[1])
    return delta[:, 0], delta[:, 1:]


def compare(tag_a: str, dir_a: Path, tag_b: str, dir_b: Path, *, n_resamples: int = 10_000, seed: int = 14001) -> dict:
    rng = np.random.default_rng(seed)
    points: dict[str, list] = {"mvtec_ad": [], "visa": []}
    samples: dict[str, list] = {"mvtec_ad": [], "visa": []}
    files = sorted(Path(dir_a).glob("*__*.npz"))
    if len(files) != 27:
        raise ValueError(f"Expected 27 class files in {dir_a}, found {len(files)}")
    for f in files:
        with np.load(f) as a, np.load(Path(dir_b) / f.name) as b:
            if not np.array_equal(a["masks"], b["masks"]):
                raise ValueError(f"{f.name}: masks differ between the two runs")
            ok = a["valid_loc"].astype(bool)
            if not np.array_equal(ok, b["valid_loc"].astype(bool)):
                raise ValueError(f"{f.name}: valid_loc differs between the two runs")
            p, s = category_deltas(a["masks"][ok], a[f"map__{tag_a}"][ok], b[f"map__{tag_b}"][ok], rng, n_resamples=n_resamples)
        ds = f.stem.split("__")[0]
        points[ds].append(p)
        samples[ds].append(s)
    out = {"tag_a": tag_a, "tag_b": tag_b, "n_resamples": n_resamples, "seed": seed}
    for row, metric in enumerate(("aupro_05", "small_aupro_05")):
        pt = {d: float(np.mean([p[row] for p in points[d]])) for d in points}
        bs = {d: np.nanmean([s[row] for s in samples[d]], axis=0) for d in samples}
        pt["eq_macro"], bs["eq_macro"] = 0.5 * (pt["mvtec_ad"] + pt["visa"]), 0.5 * (bs["mvtec_ad"] + bs["visa"])
        out[metric] = {}
        for d in pt:
            valid = bs[d][np.isfinite(bs[d])]
            if valid.size == 0:
                raise ValueError(f"No finite bootstrap resamples for {metric}/{d}")
            lo, hi = np.percentile(valid, [2.5, 97.5])
            out[metric][d] = {"delta_pp": pt[d], "ci95": [float(lo), float(hi)], "verdict": protocol_verdict(lo, hi)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("tag_a", "dir_a", "tag_b", "dir_b"):
        ap.add_argument(name)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    result = compare(args.tag_a, Path(args.dir_a), args.tag_b, Path(args.dir_b))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
