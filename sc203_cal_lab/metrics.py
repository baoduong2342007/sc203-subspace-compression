"""Exact SC203 localization/image metrics, R4 conformal deployment thresholds, and paired stratified bootstrap."""

from __future__ import annotations

import math
import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


def _binary_check(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.size == 0:
        raise ValueError("Labels and scores must be nonempty with matching shapes")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Labels must be binary and scores finite")
    return y.astype(bool).ravel(), s.ravel()


def binary_image_metrics(labels, scores) -> dict[str, float]:
    """Exact tied-score Image AUROC, Image AP, and FPR@95TPR."""
    y, s = _binary_check(labels, scores)
    total_pos = int(y.sum())
    total_neg = int((~y).sum())
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Image metrics require both positive and negative samples")

    order = np.argsort(-s, kind="stable")
    y_s = y[order]
    s_s = s[order]
    ends = np.r_[np.flatnonzero(np.diff(s_s)), len(s_s) - 1]
    tp = np.cumsum(y_s)[ends]
    fp = np.cumsum(~y_s)[ends]
    fpr = np.r_[0.0, fp / total_neg]
    tpr = np.r_[0.0, tp / total_pos]
    auroc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
    recall = tp / total_pos
    precision = tp / (ends + 1)
    ap = float(np.sum((recall - np.r_[0.0, recall[:-1]]) * precision))

    idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
    idx95 = min(idx95, len(fpr) - 1)
    return {
        "image_auroc": auroc,
        "image_ap": ap,
        "fpr_at_95tpr": float(fpr[idx95]),
    }


def pixel_metrics_device(masks: np.ndarray, maps: torch.Tensor) -> dict[str, float]:
    """Exact tied-score Pixel AUROC, Pixel AP, and Pixel F1-max on GPU/CPU."""
    device = maps.device
    y_flat = torch.as_tensor(masks.astype(bool), device=device).reshape(-1)
    s_flat = maps.reshape(-1).double()
    total_pos = int(y_flat.sum().item())
    total_neg = int(y_flat.numel() - total_pos)
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Pixel metrics require both foreground and background pixels")

    s_sorted, order = torch.sort(s_flat, descending=True, stable=True)
    y_sorted = y_flat[order]
    ends = torch.cat((
        (s_sorted[1:] != s_sorted[:-1]).nonzero(as_tuple=False).flatten(),
        torch.tensor([len(s_sorted) - 1], device=device),
    ))
    tp = y_sorted.to(torch.int64).cumsum(0)[ends].double()
    fp = (ends + 1).double() - tp
    fpr = torch.cat((torch.zeros(1, device=device, dtype=torch.float64), fp / total_neg))
    tpr = torch.cat((torch.zeros(1, device=device, dtype=torch.float64), tp / total_pos))
    auroc = float(((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5).sum().item())

    recall = tp / total_pos
    precision = tp / (ends + 1).double()
    recall_prev = torch.cat((torch.zeros(1, device=device, dtype=torch.float64), recall[:-1]))
    ap = float(((recall - recall_prev) * precision).sum().item())
    f1_max = float((2.0 * precision * recall / (precision + recall).clamp_min(1e-12)).max().item())
    return {
        "pixel_auroc": auroc,
        "pixel_ap": ap,
        "pixel_f1_max": f1_max,
    }


class ExtendedLocalization:
    """Exact connected-region AUPRO@0.05/0.30 for all, per-class Q25-small, and <0.5%-area regions.

    Preserves standard full-background FPR axis while restricting overlap average to eligible regions,
    matching `sc203_bplus/metrics.py` exactly.
    """

    def __init__(self, masks: np.ndarray, *, small_area_frac: float = 0.005):
        self.masks = masks.astype(bool)
        self.small_area_frac = float(small_area_frac)
        n_imgs, h, w = self.masks.shape
        img_pixels = float(h * w)

        region_ids = np.empty(self.masks.shape, dtype=np.int32)
        offset = 0
        for idx, mask in enumerate(self.masks):
            regions, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
            region_ids[idx] = np.where(regions > 0, regions + offset, 0)
            offset += count

        flat_ids = region_ids.ravel()
        area = np.bincount(flat_ids, minlength=offset + 1)
        if offset < 1 or not area[0]:
            raise ValueError("AUPRO requires both anomaly regions and background pixels")

        reg_areas = area[1:]
        # Per-class Q25 (inclusive <= tie convention, frozen before inspecting deltas)
        q25_thresh = float(np.quantile(reg_areas, 0.25))
        small_q25 = reg_areas <= q25_thresh
        fracs = reg_areas.astype(np.float64) / img_pixels
        small_frac = fracs < self.small_area_frac

        self.region_count = int(offset)
        self.small_q25_count = int(small_q25.sum())
        self.small_frac_count = int(small_frac.sum())
        self.q25_threshold = q25_thresh

        weights = np.zeros((3, offset + 1), dtype=np.float64)
        weights[0, 1:] = 1.0 / (reg_areas * offset)
        if self.small_q25_count > 0:
            weights[1, 1:] = small_q25.astype(np.float64) / (reg_areas * self.small_q25_count)
        if self.small_frac_count > 0:
            weights[2, 1:] = small_frac.astype(np.float64) / (reg_areas * self.small_frac_count)

        self.weights = weights
        self.region_ids = flat_ids
        self.background_count = int(area[0])
        self.device_regions: torch.Tensor | None = None
        self.device_weights: torch.Tensor | None = None

    def on_device(self, device: torch.device) -> "ExtendedLocalization":
        self.device_regions = torch.as_tensor(self.region_ids, device=device)
        self.device_weights = torch.as_tensor(self.weights, device=device)
        return self

    def evaluate_device(self, maps: torch.Tensor, *, include_pixel_metrics: bool = True) -> dict[str, float | int | None]:
        if self.device_regions is None or self.device_weights is None:
            raise RuntimeError("Call on_device(device) first")
        device = self.device_regions.device
        maps_t = torch.as_tensor(maps, device=device, dtype=torch.float32)
        scores = maps_t.flatten()
        scores, order = scores.sort(descending=True)
        regions = self.device_regions[order]
        negatives = (regions == 0).cumsum(0, dtype=torch.int32)
        boundary = torch.tensor(int(self.background_count * 0.30), device=device, dtype=negatives.dtype)
        end = min(len(order) - 1, torch.searchsorted(negatives, boundary, right=True).item())
        end = torch.searchsorted(-scores, -scores[end], right=True).item()
        scores, regions, negatives = scores[:end], regions[:end], negatives[:end]
        ties = torch.cat(((scores[1:] != scores[:-1]).nonzero().flatten(), torch.tensor([end - 1], device=device)))
        fpr = torch.cat((
            torch.zeros(1, device=device, dtype=torch.float64),
            negatives[ties].double() / self.background_count,
        ))
        overlap = torch.cat((
            torch.zeros((3, 1), device=device, dtype=torch.float64),
            self.device_weights[:, regions].cumsum(1)[:, ties],
        ), dim=1)

        def integrate(row: torch.Tensor, cap: float) -> float:
            target = torch.tensor(cap, device=device, dtype=fpr.dtype)
            index = torch.searchsorted(fpr, target, right=True).item() - 1
            x, y = fpr[: index + 1], row[: index + 1]
            area = ((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5).sum()
            width = cap - fpr[index]
            if index + 1 < len(fpr):
                endpoint = row[index] + (row[index + 1] - row[index]) * width / (fpr[index + 1] - fpr[index])
                area = area + width * (row[index] + endpoint) * 0.5
            return float(area.item() / cap)

        out: dict[str, float | int | None] = {
            "aupro_05": integrate(overlap[0], 0.05),
            "aupro_30": integrate(overlap[0], 0.30),
            "small_q25_aupro_05": integrate(overlap[1], 0.05) if self.small_q25_count > 0 else None,
            "small_frac_aupro_05": integrate(overlap[2], 0.05) if self.small_frac_count > 0 else None,
            "regions": self.region_count,
            "small_q25_regions": self.small_q25_count,
            "small_frac_regions": self.small_frac_count,
        }
        if include_pixel_metrics:
            out.update(pixel_metrics_device(self.masks, maps_t))
        return out


def evaluate_predictions(
    labels: np.ndarray,
    masks: np.ndarray,
    img_scores: np.ndarray | torch.Tensor,
    anomaly_maps: np.ndarray | torch.Tensor,
    device: torch.device,
    *,
    evaluator: ExtendedLocalization | None = None,
) -> dict[str, float | int | None]:
    """Compute full exact image + pixel + connected-region metrics (and enforce finiteness)."""
    scores_np = (
        img_scores.detach().cpu().numpy() if isinstance(img_scores, torch.Tensor) else np.asarray(img_scores)
    ).astype(np.float64).ravel()
    maps_t = (
        anomaly_maps.detach().to(device=device, dtype=torch.float32)
        if isinstance(anomaly_maps, torch.Tensor)
        else torch.as_tensor(anomaly_maps, device=device, dtype=torch.float32)
    )
    if maps_t.ndim == 4 and maps_t.shape[1] == 1:
        maps_t = maps_t.squeeze(1)
    if tuple(maps_t.shape[-2:]) != tuple(masks.shape[-2:]):
        maps_t = F.interpolate(maps_t.unsqueeze(1), size=tuple(masks.shape[-2:]), mode="bilinear", align_corners=False).squeeze(1)

    all_finite = bool(np.isfinite(scores_np).all() and torch.isfinite(maps_t).all().item())
    if not all_finite:
        raise ValueError("Non-finite anomaly scores or maps detected")

    img_m = binary_image_metrics(labels, scores_np)
    labels_arr = np.asarray(labels, dtype=np.int64).ravel()
    valid_loc = ~((labels_arr == 1) & (~masks.reshape(len(labels_arr), -1).any(axis=1)))
    if not valid_loc.all():
        valid_masks = masks[valid_loc]
        if evaluator is not None and evaluator.masks.shape == valid_masks.shape and np.array_equal(evaluator.masks, valid_masks):
            ev = evaluator
        else:
            ev = ExtendedLocalization(valid_masks).on_device(device)
        loc = ev.evaluate_device(maps_t[torch.as_tensor(valid_loc, device=maps_t.device)], include_pixel_metrics=True)
    else:
        if evaluator is not None and evaluator.masks.shape == masks.shape and np.array_equal(evaluator.masks, masks):
            ev = evaluator
        else:
            ev = ExtendedLocalization(masks).on_device(device)
        loc = ev.evaluate_device(maps_t, include_pixel_metrics=True)
    return {
        **img_m,
        **loc,
        "n_test_images": int(len(labels)),
        "n_test_good": int((labels_arr == 0).sum()),
        "n_test_bad": int((labels_arr == 1).sum()),
        "n_valid_loc_images": int(valid_loc.sum()),
        "all_finite": 1,
    }


def _wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson binomial confidence interval for count k out of n."""
    if n <= 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_conformal_deployment_threshold(
    cal_threshold_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    *,
    nominal_far: float = 0.05,
) -> dict[str, float | int | bool | None]:
    """Exact R4 conformal order-statistic threshold: `j = ceil((m + 1) * (1 - p))`, alarm if `s > s_(j)`.

    Requires `j <= m` for a finite threshold (i.e., `m >= 19` for 5%, `m >= 9` for 10%).
    """
    thr_s = np.asarray(cal_threshold_scores, dtype=np.float64).ravel()
    y = np.asarray(test_labels, dtype=np.int64).ravel()
    ts = np.asarray(test_scores, dtype=np.float64).ravel()
    m = int(thr_s.size)
    p = float(nominal_far)
    j = int(math.ceil((m + 1) * (1.0 - p)))
    feasible = bool(m > 0 and 1 <= j <= m)

    good_mask = (y == 0)
    bad_mask = (y == 1)
    n_good = int(good_mask.sum())
    n_bad = int(bad_mask.sum())

    if not feasible:
        return {
            "nominal_far": p,
            "m_threshold": m,
            "order_j": j,
            "feasible": 0,
            "threshold": None,
            "realized_far": None,
            "realized_far_ci95_low": None,
            "realized_far_ci95_high": None,
            "far_num": 0,
            "far_den": n_good,
            "realized_tpr": None,
            "tpr_num": 0,
            "tpr_den": n_bad,
        }

    sorted_cal = np.sort(thr_s)
    tau = float(sorted_cal[j - 1])
    alarms_good = int((ts[good_mask] > tau).sum())
    alarms_bad = int((ts[bad_mask] > tau).sum())
    far = alarms_good / float(max(n_good, 1))
    tpr = alarms_bad / float(max(n_bad, 1))
    ci_lo, ci_hi = _wilson_ci95(alarms_good, n_good)
    return {
        "nominal_far": p,
        "m_threshold": m,
        "order_j": j,
        "feasible": 1,
        "threshold": tau,
        "realized_far": far,
        "realized_far_ci95_low": ci_lo,
        "realized_far_ci95_high": ci_hi,
        "far_num": alarms_good,
        "far_den": n_good,
        "realized_tpr": tpr,
        "tpr_num": alarms_bad,
        "tpr_den": n_bad,
    }


def _precompute_per_image_curves(
    masks: np.ndarray,
    maps: np.ndarray,
    *,
    valid_loc: np.ndarray | None = None,
    fpr_cap: float = 0.05,
    small_area_frac: float = 0.005,
    n_bins: int = 384,
) -> dict[str, np.ndarray]:
    """Precompute per-image cumulative curves on a dense multi-zone threshold grid for exact fast bootstrap.

    When `valid_loc` is supplied, defective images with empty masks (`valid_loc[i] == False`) are
    excluded from both threshold estimation and per-image background/foreground tallies so pixel
    localization matches `evaluate_predictions` while remaining paired with image-level weights.
    """
    masks_b = np.asarray(masks, dtype=bool)
    maps_f = np.asarray(maps, dtype=np.float64)
    n_imgs, h, w = masks_b.shape
    img_pixels = float(h * w)
    vloc = np.ones(n_imgs, dtype=bool) if valid_loc is None else np.asarray(valid_loc, dtype=bool).ravel()
    if vloc.shape[0] != n_imgs:
        raise ValueError(f"valid_loc length mismatch: {vloc.shape[0]} vs {n_imgs}")

    valid_masks = masks_b[vloc]
    valid_maps = maps_f[vloc]
    bg_flat = valid_maps[~valid_masks]
    fg_flat = valid_maps[valid_masks]
    if bg_flat.size == 0 or fg_flat.size == 0:
        raise ValueError("Bootstrap requires both foreground and background pixels")

    # Multi-zone grid: dense in top tail [0, 3*fpr_cap], medium in [3*fpr_cap, 8*fpr_cap], plus fg quantiles for exact AP
    q1 = max(0.0, 1.0 - fpr_cap * 3.0)
    q2 = max(0.0, 1.0 - fpr_cap * 8.0)
    bg_q = np.concatenate([
        np.linspace(1.0, q1, n_bins),
        np.linspace(q1, q2, 96)[1:] if q1 > q2 else np.empty(0),
        np.linspace(q2, 0.0, 48)[1:] if q2 > 0.0 else np.empty(0),
    ])
    fg_q = np.linspace(1.0, 0.0, 128)
    thresholds = np.concatenate([
        np.quantile(bg_flat, bg_q),
        np.quantile(fg_flat, fg_q),
        [float(valid_maps.max()), float(valid_maps.min())],
    ])
    thresholds = np.unique(thresholds)[::-1]
    t_len = len(thresholds)

    bg_counts = np.zeros((n_imgs, t_len), dtype=np.float64)
    fg_counts = np.zeros((n_imgs, t_len), dtype=np.float64)
    bg_totals = np.zeros(n_imgs, dtype=np.float64)
    fg_totals = np.zeros(n_imgs, dtype=np.float64)
    ov_all = np.zeros((n_imgs, t_len), dtype=np.float64)
    rc_all = np.zeros(n_imgs, dtype=np.float64)
    ov_small = np.zeros((n_imgs, t_len), dtype=np.float64)
    rc_small = np.zeros(n_imgs, dtype=np.float64)

    for i in range(n_imgs):
        if not vloc[i]:
            continue
        m_i = masks_b[i]
        s_i = maps_f[i]
        bg_v = s_i[~m_i]
        bg_totals[i] = float(bg_v.size)
        if bg_v.size > 0:
            bg_s = np.sort(bg_v)
            bg_counts[i] = (bg_v.size - np.searchsorted(bg_s, thresholds, side="left")).astype(np.float64)

        if m_i.any():
            fg_v = s_i[m_i]
            fg_totals[i] = float(fg_v.size)
            fg_s = np.sort(fg_v)
            fg_counts[i] = (fg_v.size - np.searchsorted(fg_s, thresholds, side="left")).astype(np.float64)

            labeled, cnt = ndimage.label(m_i, structure=np.ones((3, 3), dtype=bool))
            rc_all[i] = float(cnt)
            s_cnt = 0
            for rid in range(1, cnt + 1):
                r_mask = (labeled == rid)
                r_vals = np.sort(s_i[r_mask])
                curve = (r_vals.size - np.searchsorted(r_vals, thresholds, side="left")).astype(np.float64) / float(r_vals.size)
                ov_all[i] += curve
                if (float(r_vals.size) / img_pixels) < small_area_frac:
                    ov_small[i] += curve
                    s_cnt += 1
            rc_small[i] = float(s_cnt)

    return {
        "bg_counts": bg_counts,
        "fg_counts": fg_counts,
        "bg_totals": bg_totals,
        "fg_totals": fg_totals,
        "ov_all": ov_all,
        "rc_all": rc_all,
        "ov_small": ov_small,
        "rc_small": rc_small,
    }


def _batch_pro_and_ap(
    curves: dict[str, np.ndarray],
    weights: np.ndarray,
    *,
    fpr_cap: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(aupro_05, small_frac_aupro_05, pixel_ap)` for B whole-image bootstrap resamples."""
    b = weights.shape[0]
    tot_bg = weights @ curves["bg_totals"]
    tot_fg = weights @ curves["fg_totals"]
    tot_rc = weights @ curves["rc_all"]
    tot_rc_sm = weights @ curves["rc_small"]

    bg_c = weights @ curves["bg_counts"]
    fg_c = weights @ curves["fg_counts"]
    fpr_mat = bg_c / np.maximum(tot_bg[:, None], 1.0)
    pro_all = (weights @ curves["ov_all"]) / np.maximum(tot_rc[:, None], 1.0)
    pro_sm = (weights @ curves["ov_small"]) / np.maximum(tot_rc_sm[:, None], 1.0)

    # Pixel AP via exact step sum on dense grid
    rec = fg_c / np.maximum(tot_fg[:, None], 1.0)
    prec = fg_c / np.maximum(fg_c + bg_c, 1.0)
    rec_prev = np.concatenate([np.zeros((b, 1), dtype=np.float64), rec[:, :-1]], axis=1)
    ap_arr = np.sum((rec - rec_prev) * prec, axis=1)
    ap_arr = np.where(tot_fg > 0, ap_arr, np.nan)

    # Trapezoid AUPRO@fpr_cap
    zcol = np.zeros((b, 1), dtype=np.float64)
    fpr_p = np.concatenate([zcol, fpr_mat], axis=1)
    pro_all_p = np.concatenate([zcol, pro_all], axis=1)
    pro_sm_p = np.concatenate([zcol, pro_sm], axis=1)

    aupro_arr = np.full(b, np.nan, dtype=np.float64)
    aupro_sm_arr = np.full(b, np.nan, dtype=np.float64)

    for k in range(b):
        if tot_bg[k] <= 0 or tot_rc[k] <= 0:
            continue
        x = fpr_p[k]
        idx = int(np.searchsorted(x, fpr_cap, side="right")) - 1
        idx = max(0, min(idx, len(x) - 1))
        width = fpr_cap - x[idx]
        dx = x[1 : idx + 1] - x[:idx]

        def _int_row(y: np.ndarray) -> float:
            area = float(np.sum(dx * (y[1 : idx + 1] + y[:idx]) * 0.5))
            if width > 0.0 and idx + 1 < len(x) and x[idx + 1] > x[idx]:
                end_y = y[idx] + (y[idx + 1] - y[idx]) * (width / (x[idx + 1] - x[idx]))
                area += float(width * (y[idx] + end_y) * 0.5)
            elif width > 0.0:
                area += float(width * y[idx])
            return area / fpr_cap

        aupro_arr[k] = _int_row(pro_all_p[k])
        if tot_rc_sm[k] > 0:
            aupro_sm_arr[k] = _int_row(pro_sm_p[k])

    return aupro_arr, aupro_sm_arr, ap_arr


def _batch_image_metrics_weighted(
    labels: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact weighted Image AUROC and FPR@95TPR across B stratified whole-image resamples."""
    y = np.asarray(labels, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    order = np.argsort(-s, kind="stable")
    y_s = y[order]
    s_s = s[order]
    w_s = weights[:, order]  # (B, N)
    ends = np.r_[np.flatnonzero(np.diff(s_s)), len(s_s) - 1]

    tp_all = np.cumsum(w_s * y_s[None, :], axis=1)[:, ends]
    fp_all = np.cumsum(w_s * (~y_s)[None, :], axis=1)[:, ends]
    tot_pos = np.maximum(tp_all[:, -1:], 1.0)
    tot_neg = np.maximum(fp_all[:, -1:], 1.0)

    b = weights.shape[0]
    z = np.zeros((b, 1), dtype=np.float64)
    tpr = np.concatenate([z, tp_all / tot_pos], axis=1)
    fpr = np.concatenate([z, fp_all / tot_neg], axis=1)
    auroc = np.sum(np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) * 0.5, axis=1)

    fpr95 = np.empty(b, dtype=np.float64)
    for k in range(b):
        idx = int(np.searchsorted(tpr[k], 0.95, side="left"))
        fpr95[k] = fpr[k, min(idx, fpr.shape[1] - 1)]
    return auroc, fpr95


def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    """Mean along axis=0 ignoring NaNs without emitting empty-slice RuntimeWarnings."""
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=0)
    tot = np.where(valid, arr, 0.0).sum(axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def paired_stratified_image_bootstrap(
    per_category_items: list[dict],
    *,
    n_resamples: int = 2000,
    fpr_cap: float = 0.05,
    seed: int = 0,
    n_bins: int = 384,
) -> dict:
    """Paired whole-image stratified bootstrap (resampling within good & bad strata per class).

    Each item must provide: `dataset`, `category`, `labels`, `masks`, `scores_a`, `scores_b`, `maps_a`, `maps_b`.
    Returns delta = Candidate (A) - Baseline (B) in percentage points (pp) with 95% percentile CIs
    for both per-dataset macros and equal-dataset macro (`0.5 * MVTec + 0.5 * VisA`).
    """
    if not per_category_items:
        raise ValueError("per_category_items must be nonempty")

    rng = np.random.default_rng(int(seed))
    metric_names = ("pixel_ap", "aupro_05", "small_frac_aupro_05", "image_auroc", "fpr_at_95tpr")
    n_cats = len(per_category_items)
    deltas = {m: np.full((n_cats, n_resamples), np.nan, dtype=np.float64) for m in metric_names}
    per_cat_out: dict[str, dict] = {}
    ds_indices: dict[str, list[int]] = {}

    for c_idx, item in enumerate(per_category_items):
        ds = str(item["dataset"])
        cat = str(item["category"])
        ds_indices.setdefault(ds, []).append(c_idx)

        labels = np.asarray(item["labels"], dtype=np.int64)
        masks = np.asarray(item["masks"], dtype=bool)
        n_imgs = len(labels)

        # Stratified whole-image multinomial weights (paired across A & B!)
        good_idx = np.flatnonzero(labels == 0)
        bad_idx = np.flatnonzero(labels == 1)
        weights = np.zeros((n_resamples, n_imgs), dtype=np.float64)
        if good_idx.size > 0:
            p_g = np.full(good_idx.size, 1.0 / good_idx.size, dtype=np.float64)
            weights[:, good_idx] = rng.multinomial(good_idx.size, p_g, size=n_resamples)
        if bad_idx.size > 0:
            p_b = np.full(bad_idx.size, 1.0 / bad_idx.size, dtype=np.float64)
            weights[:, bad_idx] = rng.multinomial(bad_idx.size, p_b, size=n_resamples)

        valid_loc = ~((labels == 1) & (~masks.reshape(n_imgs, -1).any(axis=1)))
        cur_a = _precompute_per_image_curves(masks, item["maps_a"], valid_loc=valid_loc, fpr_cap=fpr_cap, n_bins=n_bins)
        cur_b = _precompute_per_image_curves(masks, item["maps_b"], valid_loc=valid_loc, fpr_cap=fpr_cap, n_bins=n_bins)
        pro_a, sm_a, ap_a = _batch_pro_and_ap(cur_a, weights, fpr_cap=fpr_cap)
        pro_b, sm_b, ap_b = _batch_pro_and_ap(cur_b, weights, fpr_cap=fpr_cap)
        auc_a, fpr95_a = _batch_image_metrics_weighted(labels, item["scores_a"], weights)
        auc_b, fpr95_b = _batch_image_metrics_weighted(labels, item["scores_b"], weights)

        cat_d = {
            "pixel_ap": 100.0 * (ap_a - ap_b),
            "aupro_05": 100.0 * (pro_a - pro_b),
            "small_frac_aupro_05": 100.0 * (sm_a - sm_b),
            "image_auroc": 100.0 * (auc_a - auc_b),
            "fpr_at_95tpr": 100.0 * (fpr95_a - fpr95_b),
        }
        key = f"{ds}/{cat}"
        per_cat_out[key] = {}
        for m in metric_names:
            deltas[m][c_idx] = cat_d[m]
            v = cat_d[m][np.isfinite(cat_d[m])]
            per_cat_out[key][m] = (
                {
                    "delta_mean_pp": float(np.mean(v)),
                    "ci95_low_pp": float(np.percentile(v, 2.5)),
                    "ci95_high_pp": float(np.percentile(v, 97.5)),
                    "valid": int(v.size),
                }
                if v.size > 0
                else None
            )

    def _summarize_indices(idxs: list[int]) -> dict:
        out = {}
        for m in metric_names:
            mac = _safe_nanmean_axis0(deltas[m][idxs])
            v = mac[np.isfinite(mac)]
            out[m] = (
                {
                    "delta_mean_pp": float(np.mean(v)),
                    "ci95_low_pp": float(np.percentile(v, 2.5)),
                    "ci95_high_pp": float(np.percentile(v, 97.5)),
                    "valid": int(v.size),
                }
                if v.size > 0
                else None
            )
        return out

    by_dataset = {ds: _summarize_indices(idxs) for ds, idxs in ds_indices.items()}

    # Equal-dataset macro (average dataset macros equally, e.g., 0.5*MVTec + 0.5*VisA)
    equal_ds = {}
    for m in metric_names:
        ds_vecs = [_safe_nanmean_axis0(deltas[m][idxs]) for idxs in ds_indices.values()]
        eq = _safe_nanmean_axis0(np.stack(ds_vecs, axis=0))
        v = eq[np.isfinite(eq)]
        equal_ds[m] = (
            {
                "delta_mean_pp": float(np.mean(v)),
                "ci95_low_pp": float(np.percentile(v, 2.5)),
                "ci95_high_pp": float(np.percentile(v, 97.5)),
                "valid": int(v.size),
            }
            if v.size > 0
            else None
        )

    return {
        "n_resamples": int(n_resamples),
        "n_categories": int(n_cats),
        "equal_dataset_macro": equal_ds,
        "by_dataset": by_dataset,
        "per_category": per_cat_out,
        "raw_deltas_pp": deltas,
        "item_keys": [f"{it['dataset']}/{it['category']}" for it in per_category_items],
    }


def summarize_stratum_from_bootstrap(
    boot_result: dict,
    selected_keys: set[str],
) -> dict:
    """Summarize paired CI95 over any named stratum (e.g., Textures-5, Unaligned-5, Non-Canary-19)."""
    idxs = [i for i, k in enumerate(boot_result["item_keys"]) if k in selected_keys]
    if not idxs:
        return {}
    out = {"n_categories": len(idxs)}
    for m, arr in boot_result["raw_deltas_pp"].items():
        mac = _safe_nanmean_axis0(arr[idxs])
        v = mac[np.isfinite(mac)]
        out[m] = (
            {
                "delta_mean_pp": float(np.mean(v)),
                "ci95_low_pp": float(np.percentile(v, 2.5)),
                "ci95_high_pp": float(np.percentile(v, 97.5)),
            }
            if v.size > 0
            else None
        )
    return out
