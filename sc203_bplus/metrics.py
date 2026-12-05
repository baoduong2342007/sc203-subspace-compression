"""Fixed localization metrics (eligible-first Q25 + original-mask <0.5%) and paired image-cluster bootstrap."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


def _binary_check(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.size == 0:
        raise ValueError("Labels and scores must be nonempty with matching shapes")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Labels must be binary and scores finite")
    return labels.astype(bool).ravel(), scores.ravel()


def binary_auroc_and_ap(labels, scores) -> tuple[float | None, float | None]:
    """Exact tied-score AUROC and step-wise Average Precision (PR-AUC)."""
    y, s = _binary_check(labels, scores)
    total_pos = int(y.sum())
    total_neg = int((~y).sum())
    if total_pos == 0 or total_neg == 0:
        return None, None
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
    return auroc, ap


def pixel_auroc_and_ap_device(masks: np.ndarray, maps: torch.Tensor) -> tuple[float, float]:
    """Fast exact tied-score Pixel AUROC and Pixel AP on GPU/CPU torch."""
    device = maps.device
    y_flat = torch.as_tensor(masks.astype(bool), device=device).reshape(-1)
    s_flat = maps.reshape(-1).double()
    total_pos = int(y_flat.sum().item())
    total_neg = int(y_flat.numel() - total_pos)
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Pixel AUROC/AP requires both foreground and background pixels")

    s_sorted, order = torch.sort(s_flat, descending=True, stable=True)
    y_sorted = y_flat[order]
    ends = torch.cat((
        (s_sorted[1:] != s_sorted[:-1]).nonzero(as_tuple=False).flatten(),
        torch.tensor([len(s_sorted) - 1], device=device),
    ))
    y_int = y_sorted.to(torch.int64)
    tp = y_int.cumsum(0)[ends].double()
    fp = (ends + 1).double() - tp
    fpr = torch.cat((torch.zeros(1, device=device, dtype=torch.float64), fp / total_neg))
    tpr = torch.cat((torch.zeros(1, device=device, dtype=torch.float64), tp / total_pos))
    auroc = float(((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5).sum().item())

    recall = tp / total_pos
    precision = tp / (ends + 1).double()
    recall_prev = torch.cat((torch.zeros(1, device=device, dtype=torch.float64), recall[:-1]))
    ap = float(((recall - recall_prev) * precision).sum().item())
    return auroc, ap


class ExtendedLocalization:
    """Exact connected-region AU-PRO at 5%, 10%, 30% FPR for all, Q25-small, and <0.5%-area regions.

    Fixes zero-division when min_small_area > 0 by filtering eligible = (area >= min_small_area)
    BEFORE computing the Q25 threshold.
    """

    def __init__(
        self,
        masks: np.ndarray,
        *,
        min_small_area: int = 0,
        small_area_frac: float = 0.005,
        region_area_frac_override: np.ndarray | None = None,
    ):
        self.masks = masks.astype(bool)
        self.min_small_area = int(min_small_area)
        self.small_area_frac = float(small_area_frac)
        n_imgs, h, w = self.masks.shape
        img_pixels = float(h * w)

        region_ids = np.empty(self.masks.shape, dtype=np.int32)
        offset = 0
        for index, mask in enumerate(self.masks):
            regions, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
            region_ids[index] = np.where(regions > 0, regions + offset, 0)
            offset += count

        flat_ids = region_ids.ravel()
        area = np.bincount(flat_ids, minlength=offset + 1)
        if offset < 1 or not area[0]:
            raise ValueError("AUPRO requires anomaly regions and background pixels")

        reg_areas = area[1:]
        # Eligible-first filtering prevents Q25 = 1px -> small_count = 0 crash!
        eligible = reg_areas >= self.min_small_area if self.min_small_area > 0 else np.ones(offset, dtype=bool)
        if eligible.any():
            q25_thresh = float(np.quantile(reg_areas[eligible], 0.25))
            small_q25 = eligible & (reg_areas <= q25_thresh)
        else:
            q25_thresh = float("nan")
            small_q25 = np.zeros(offset, dtype=bool)

        # Area-fraction (< 0.5% of image area) definition; optionally locked from original-res masks
        if region_area_frac_override is not None:
            if len(region_area_frac_override) != offset:
                raise ValueError("region_area_frac_override length must match region count")
            fracs = np.asarray(region_area_frac_override, dtype=np.float64)
        else:
            fracs = reg_areas.astype(np.float64) / img_pixels
        small_frac = eligible & (fracs < self.small_area_frac)

        self.region_count = int(offset)
        self.eligible_count = int(eligible.sum())
        self.small_count = int(small_q25.sum())
        self.small_frac_count = int(small_frac.sum())
        self.q25_threshold = q25_thresh

        # 3 weight rows: [0]=all regions, [1]=Q25 small, [2]=<0.5% small
        weights = np.zeros((3, offset + 1), dtype=np.float64)
        weights[0, 1:] = 1.0 / (reg_areas * offset)
        if self.small_count > 0:
            weights[1, 1:] = small_q25.astype(np.float64) / (reg_areas * self.small_count)
        if self.small_frac_count > 0:
            weights[2, 1:] = small_frac.astype(np.float64) / (reg_areas * self.small_frac_count)

        self.weights = weights
        self.region_ids = flat_ids
        self.region_ids_3d = region_ids
        self.region_areas = reg_areas
        self.background_count = int(area[0])
        self.device_regions = None
        self.device_weights = None

    def on_device(self, device: torch.device):
        self.device_regions = torch.as_tensor(self.region_ids, device=device)
        self.device_weights = torch.as_tensor(self.weights, device=device)
        return self

    def evaluate_device(self, maps: torch.Tensor, *, include_pixel_metrics: bool = True) -> dict[str, float | int | None]:
        if self.device_regions is None:
            raise RuntimeError("Call on_device(device) before evaluate_device")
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
            "aupro_10": integrate(overlap[0], 0.10),
            "aupro_30": integrate(overlap[0], 0.30),
            "small_aupro_05": integrate(overlap[1], 0.05) if self.small_count > 0 else None,
            "small_aupro_10": integrate(overlap[1], 0.10) if self.small_count > 0 else None,
            "small_aupro_30": integrate(overlap[1], 0.30) if self.small_count > 0 else None,
            "small_frac_aupro_05": integrate(overlap[2], 0.05) if self.small_frac_count > 0 else None,
            "small_frac_aupro_30": integrate(overlap[2], 0.30) if self.small_frac_count > 0 else None,
            "regions": self.region_count,
            "eligible_regions": self.eligible_count,
            "small_regions": self.small_count,
            "small_frac_regions": self.small_frac_count,
            "min_small_area": self.min_small_area,
        }
        if include_pixel_metrics:
            p_auroc, p_ap = pixel_auroc_and_ap_device(self.masks, maps_t)
            out["pixel_auroc"] = p_auroc
            out["pixel_ap"] = p_ap
        return out


def evaluate_predictions(
    labels: np.ndarray,
    masks: np.ndarray,
    img_scores: np.ndarray | torch.Tensor,
    anomaly_maps: np.ndarray | torch.Tensor,
    device: torch.device,
    *,
    evaluator: ExtendedLocalization | None = None,
    min_small_area: int = 0,
    out_size: tuple[int, int] | None = None,
) -> dict[str, float | int | None]:
    """Compute exact image + pixel + connected-region PRO metrics."""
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
    target_hw = out_size if out_size is not None else tuple(masks.shape[-2:])
    if tuple(maps_t.shape[-2:]) != target_hw:
        maps_t = F.interpolate(maps_t.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False).squeeze(1)
    if not np.isfinite(scores_np).all() or not torch.isfinite(maps_t).all():
        raise ValueError("Non-finite anomaly scores or maps detected")

    img_auroc, img_ap = binary_auroc_and_ap(labels, scores_np)
    valid_loc = ~((labels == 1) & (~masks.reshape(len(labels), -1).any(axis=1)))
    if not valid_loc.all():
        valid_masks = masks[valid_loc]
        if evaluator is not None and evaluator.masks.shape == valid_masks.shape and np.array_equal(evaluator.masks, valid_masks):
            ev = evaluator
        else:
            ev = ExtendedLocalization(valid_masks, min_small_area=min_small_area).on_device(device)
        loc = ev.evaluate_device(maps_t[torch.as_tensor(valid_loc, device=maps_t.device)])
    else:
        if evaluator is not None and evaluator.masks.shape == masks.shape and np.array_equal(evaluator.masks, masks):
            ev = evaluator
        else:
            ev = ExtendedLocalization(masks, min_small_area=min_small_area).on_device(device)
        loc = ev.evaluate_device(maps_t)
    return {"image_auroc": img_auroc, "image_ap": img_ap, **loc}


def exact_aupro_reference(
    masks: np.ndarray,
    maps: np.ndarray,
    *,
    fpr_cap: float = 0.05,
) -> float:
    """Reference all-unique-threshold exact trapezoid AUPRO@fpr_cap in pure NumPy/SciPy.

    Used to verify the vectorized bootstrap evaluator on tied scores and skewed resamples.
    """
    masks_b = np.asarray(masks, dtype=bool)
    maps_f = np.asarray(maps, dtype=np.float64)
    bg_vals = maps_f[~masks_b]
    if bg_vals.size == 0:
        raise ValueError("No background pixels")

    # Collect per-region score arrays (8-connectivity, matching ExtendedLocalization)
    regions: list[np.ndarray] = []
    for i in range(masks_b.shape[0]):
        if not masks_b[i].any():
            continue
        labeled, count = ndimage.label(masks_b[i], structure=np.ones((3, 3), dtype=bool))
        for rid in range(1, count + 1):
            regions.append(maps_f[i][labeled == rid])
    if not regions:
        raise ValueError("No foreground regions")

    # All distinct threshold values across bg + fg in strictly descending order
    all_vals = np.concatenate([bg_vals] + regions)
    thresholds = np.unique(all_vals)[::-1]

    bg_sorted = np.sort(bg_vals)
    idx_bg = np.searchsorted(bg_sorted, thresholds, side="left")
    fpr = (bg_vals.size - idx_bg).astype(np.float64) / float(bg_vals.size)

    pro_sum = np.zeros(len(thresholds), dtype=np.float64)
    for r_vals in regions:
        r_sorted = np.sort(r_vals)
        idx_r = np.searchsorted(r_sorted, thresholds, side="left")
        pro_sum += (r_vals.size - idx_r).astype(np.float64) / float(r_vals.size)
    pro = pro_sum / float(len(regions))

    # Prepend (0, 0)
    fpr = np.concatenate([[0.0], fpr])
    pro = np.concatenate([[0.0], pro])

    idx = int(np.searchsorted(fpr, fpr_cap, side="right")) - 1
    idx = max(0, min(idx, len(fpr) - 1))
    area = float(np.sum((fpr[1 : idx + 1] - fpr[:idx]) * (pro[1 : idx + 1] + pro[:idx]) * 0.5))
    width = fpr_cap - fpr[idx]
    if width > 0.0 and idx + 1 < len(fpr) and fpr[idx + 1] > fpr[idx]:
        end_y = pro[idx] + (pro[idx + 1] - pro[idx]) * (width / (fpr[idx + 1] - fpr[idx]))
        area += float(width * (pro[idx] + end_y) * 0.5)
    elif width > 0.0:
        area += float(width * pro[idx])
    return area / fpr_cap


def _fast_aupro_curve_per_image(
    masks: np.ndarray,
    maps: np.ndarray,
    *,
    fpr_cap: float = 0.05,
    n_bins: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-image background counts and per-image region-overlap curves on a dense multi-zone quantile grid.

    Covers [0, 3*fpr_cap] densely (n_bins points), [3*fpr_cap, 8*fpr_cap] at medium density (128 points),
    and [8*fpr_cap, 1.0] down to min(all scores) so even extreme small-N bootstrap resamples strictly bracket
    fpr_cap on both sides without tail truncation.
    """
    n_imgs = masks.shape[0]
    maps_f = np.asarray(maps, dtype=np.float64)
    masks_b = np.asarray(masks, dtype=bool)
    bg_flat = maps_f[~masks_b]
    if bg_flat.size == 0:
        raise ValueError("No background pixels for bootstrap")

    q1_end = max(0.0, 1.0 - fpr_cap * 3.0)
    q2_end = max(0.0, 1.0 - fpr_cap * 8.0)
    q_parts = [np.linspace(1.0, q1_end, n_bins)]
    if q1_end > q2_end:
        q_parts.append(np.linspace(q1_end, q2_end, 128)[1:])
    if q2_end > 0.0:
        q_parts.append(np.linspace(q2_end, 0.0, 64)[1:])
    q_grid = np.concatenate(q_parts)

    thresholds = np.quantile(bg_flat, q_grid)
    # Include global min/max across all pixels (bg + fg) so fpr reaches 0 and 1 cleanly
    thresholds = np.concatenate([thresholds, [float(maps_f.max()), float(maps_f.min())]])
    thresholds = np.unique(thresholds)[::-1]  # strictly descending
    m_thr = len(thresholds)

    bg_counts = np.zeros((n_imgs, m_thr), dtype=np.float64)
    bg_totals = np.zeros(n_imgs, dtype=np.float64)
    reg_overlap_sums = np.zeros((n_imgs, m_thr), dtype=np.float64)
    reg_counts = np.zeros(n_imgs, dtype=np.float64)

    for i in range(n_imgs):
        m_i = masks_b[i]
        s_i = maps_f[i]
        bg_vals = s_i[~m_i]
        bg_totals[i] = float(bg_vals.size)
        if bg_vals.size > 0:
            bg_sorted = np.sort(bg_vals)
            # Count bg >= threshold via searchsorted on sorted ascending array
            idx = np.searchsorted(bg_sorted, thresholds, side="left")
            bg_counts[i] = (bg_vals.size - idx).astype(np.float64)

        if m_i.any():
            labeled, count = ndimage.label(m_i, structure=np.ones((3, 3), dtype=bool))
            reg_counts[i] = float(count)
            for rid in range(1, count + 1):
                r_vals = np.sort(s_i[labeled == rid])
                idx_r = np.searchsorted(r_vals, thresholds, side="left")
                reg_overlap_sums[i] += (r_vals.size - idx_r).astype(np.float64) / float(r_vals.size)

    return bg_counts, bg_totals, reg_overlap_sums, reg_counts


def _integrate_pro_batch(
    bg_counts: np.ndarray,
    bg_totals: np.ndarray,
    reg_overlaps: np.ndarray,
    reg_counts: np.ndarray,
    sample_weights: np.ndarray,
    fpr_cap: float = 0.05,
) -> np.ndarray:
    """Vectorized trapezoid integration of AUPRO@fpr_cap for B bootstrap resamples."""
    # sample_weights: (B, N_imgs) integer multiplicity matrix
    tot_bg = sample_weights @ bg_totals                                # (B,)
    tot_reg = sample_weights @ reg_counts                              # (B,)
    fpr = (sample_weights @ bg_counts) / np.maximum(tot_bg[:, None], 1.0)     # (B, T)
    pro = (sample_weights @ reg_overlaps) / np.maximum(tot_reg[:, None], 1.0) # (B, T)

    # Prepend origin (0, 0)
    b = sample_weights.shape[0]
    fpr = np.concatenate([np.zeros((b, 1), dtype=np.float64), fpr], axis=1)
    pro = np.concatenate([np.zeros((b, 1), dtype=np.float64), pro], axis=1)

    out = np.full(b, np.nan, dtype=np.float64)
    for k in range(b):
        if tot_reg[k] <= 0 or tot_bg[k] <= 0:
            continue
        x = fpr[k]
        y = pro[k]
        idx = int(np.searchsorted(x, fpr_cap, side="right")) - 1
        idx = max(0, min(idx, len(x) - 1))
        area = float(np.sum((x[1 : idx + 1] - x[:idx]) * (y[1 : idx + 1] + y[:idx]) * 0.5))
        width = fpr_cap - x[idx]
        if width > 0.0 and idx + 1 < len(x) and x[idx + 1] > x[idx]:
            end_y = y[idx] + (y[idx + 1] - y[idx]) * (width / (x[idx + 1] - x[idx]))
            area += float(width * (y[idx] + end_y) * 0.5)
        elif width > 0.0:
            area += float(width * y[idx])
        out[k] = area / fpr_cap
    return out


def paired_image_bootstrap(
    per_category_data: list[dict],
    *,
    n_resamples: int = 10_000,
    fpr_cap: float = 0.05,
    seed: int = 0,
    n_bins: int = 512,
) -> dict:
    """Exact paired image-cluster bootstrap of delta = AUPRO(A) - AUPRO(B) in percentage points (pp).

    Each item in per_category_data must have:
      - 'category': str
      - 'masks': np.ndarray (N, H, W) bool
      - 'maps_a': np.ndarray (N, H, W) float32 (candidate, e.g. adaptive)
      - 'maps_b': np.ndarray (N, H, W) float32 (baseline, e.g. top-INT8)
    Resamples image indices within each category (keeping all masks/regions of an image together),
    averages across categories per bootstrap replicate, and returns 95% percentile CI in pp.
    """
    if not per_category_data:
        raise ValueError("per_category_data must be nonempty")
    rng = np.random.default_rng(seed)
    n_cats = len(per_category_data)
    cat_deltas = np.zeros((n_cats, n_resamples), dtype=np.float64)
    per_cat_summary = {}

    for c_idx, item in enumerate(per_category_data):
        masks = np.asarray(item["masks"], dtype=bool)
        maps_a = np.asarray(item["maps_a"], dtype=np.float32)
        maps_b = np.asarray(item["maps_b"], dtype=np.float32)
        if maps_a.shape != masks.shape or maps_b.shape != masks.shape:
            raise ValueError(f"Shape mismatch in category {item['category']}")

        # Exclude defective images with empty masks identically to evaluate_predictions (valid_loc)
        valid_loc: np.ndarray | None = None
        if item.get("valid_loc") is not None:
            valid_loc = np.asarray(item["valid_loc"], dtype=bool).ravel()
        elif item.get("labels") is not None:
            lbls = np.asarray(item["labels"], dtype=np.int64).ravel()
            if lbls.shape[0] != masks.shape[0]:
                raise ValueError(f"Label count mismatch in category {item['category']}")
            valid_loc = ~((lbls == 1) & (~masks.reshape(len(lbls), -1).any(axis=1)))
        if valid_loc is not None:
            if valid_loc.shape[0] != masks.shape[0]:
                raise ValueError(f"valid_loc count mismatch in category {item['category']}")
            if not valid_loc.all():
                masks = masks[valid_loc]
                maps_a = maps_a[valid_loc]
                maps_b = maps_b[valid_loc]

        n_imgs = masks.shape[0]
        if n_imgs == 0:
            raise ValueError(f"No valid localization images remaining in category {item['category']}")

        bg_a, tot_a, ov_a, rc_a = _fast_aupro_curve_per_image(masks, maps_a, fpr_cap=fpr_cap, n_bins=n_bins)
        bg_b, tot_b, ov_b, rc_b = _fast_aupro_curve_per_image(masks, maps_b, fpr_cap=fpr_cap, n_bins=n_bins)

        # Draw multinomial image counts (B, N_imgs) — identical indices for A and B (paired!)
        probs = np.full(n_imgs, 1.0 / n_imgs, dtype=np.float64)
        weights = rng.multinomial(n_imgs, probs, size=n_resamples).astype(np.float64)

        aupro_a = _integrate_pro_batch(bg_a, tot_a, ov_a, rc_a, weights, fpr_cap=fpr_cap)
        aupro_b = _integrate_pro_batch(bg_b, tot_b, ov_b, rc_b, weights, fpr_cap=fpr_cap)
        delta_pp = 100.0 * (aupro_a - aupro_b)
        cat_deltas[c_idx] = delta_pp
        valid = delta_pp[np.isfinite(delta_pp)]
        per_cat_summary[item["category"]] = {
            "delta_mean_pp": float(np.mean(valid)),
            "ci95_low_pp": float(np.percentile(valid, 2.5)),
            "ci95_high_pp": float(np.percentile(valid, 97.5)),
            "valid_resamples": int(valid.size),
        }

    macro_delta = np.nanmean(cat_deltas, axis=0)
    valid_macro = macro_delta[np.isfinite(macro_delta)]
    return {
        "n_resamples": int(n_resamples),
        "n_categories": int(n_cats),
        "macro_delta_mean_pp": float(np.mean(valid_macro)),
        "macro_ci95_low_pp": float(np.percentile(valid_macro, 2.5)),
        "macro_ci95_high_pp": float(np.percentile(valid_macro, 97.5)),
        "per_category": per_cat_summary,
        "macro_samples_pp": valid_macro,  # caller can combine across datasets before serializing
    }
