"""Exact localization, Pixel AP, Pixel F1-max, AUPRO@0.05, Image AUROC, and FPR@95TPR metrics."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 4.0) -> torch.Tensor:
    """Exact 2D separable Gaussian blur matching SC203 (k=3, sigma=4.0)."""
    if sigma <= 0.0 or k_size <= 1:
        return maps
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float64)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = (k1 / k1.sum()).float()
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def upsample_and_fuse_maps(
    native_maps_per_scale: list[torch.Tensor],
    weights: tuple[float, ...] | list[float],
    *,
    out_size: tuple[int, int] = (224, 224),
    blur_ksize: int = 3,
    blur_sigma: float = 4.0,
) -> torch.Tensor:
    """Bilinearly project each native `(N, H_p, W_p)` score grid to `out_size`, optionally blur, and fuse."""
    if len(native_maps_per_scale) != len(weights):
        raise ValueError("Scale count must match weights length")
    fused = None
    for m, w in zip(native_maps_per_scale, weights, strict=True):
        if float(w) == 0.0:
            continue
        up = F.interpolate(m.float().unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        if blur_sigma > 0.0 and blur_ksize > 1:
            up = gaussian_blur_separable(up, k_size=blur_ksize, sigma=blur_sigma)
        fused = (float(w) * up) if fused is None else (fused + float(w) * up)
    assert fused is not None
    return fused


def topk_mean_score(maps: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of top-k highest pixels per image on `(N, H, W)` anomaly maps."""
    flat = maps.flatten(1)
    k_eff = min(max(1, int(k)), int(flat.shape[1]))
    return flat.topk(k_eff, dim=1).values.mean(dim=1)


def max_box_avg_score(maps: torch.Tensor, k_size: int = 7) -> torch.Tensor:
    """Support-sensitive image score: max of `k_size x k_size` contiguous moving average on `(N, H, W)` maps."""
    x = maps.float().unsqueeze(1)
    pad = k_size // 2
    avg = F.avg_pool2d(x, kernel_size=k_size, stride=1, padding=pad, count_include_pad=False)
    return avg.flatten(1).amax(dim=1)


def _binary_check(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.size == 0:
        raise ValueError("Labels and scores must be nonempty with matching shapes")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Labels must be binary and scores finite")
    return y.astype(bool).ravel(), s.ravel()


def binary_image_metrics(labels, scores) -> dict[str, float]:
    """Exact tied-score Image AUROC, Image AP, and FPR@95TPR (fraction of normal images flagged at 95% TPR)."""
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

    # Smallest FPR where TPR >= 0.95 (exact step-function operating point)
    idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
    idx95 = min(idx95, len(fpr) - 1)
    fpr_at_95tpr = float(fpr[idx95])
    return {
        "image_auroc": auroc,
        "image_ap": ap,
        "fpr_at_95tpr": fpr_at_95tpr,
    }


def pixel_metrics_device(masks: np.ndarray, maps: torch.Tensor) -> dict[str, float]:
    """Exact tied-score Pixel AUROC, Pixel AP, and Pixel F1-max on GPU/CPU torch."""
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

    denom = (precision + recall).clamp_min(1e-12)
    f1_max = float((2.0 * precision * recall / denom).max().item())
    return {
        "pixel_auroc": auroc,
        "pixel_ap": ap,
        "pixel_f1_max": f1_max,
    }


class FastAUPROEvaluator:
    """Exact connected-region AUPRO@0.05 & AUPRO@0.30 (8-connectivity, matching SC203)."""

    def __init__(self, masks: np.ndarray):
        self.masks = masks.astype(bool)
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

        weights = np.zeros(offset + 1, dtype=np.float64)
        weights[1:] = 1.0 / (area[1:] * offset)

        self.region_count = int(offset)
        self.background_count = int(area[0])
        self.region_ids = flat_ids
        self.weights = weights
        self._dev_regions: torch.Tensor | None = None
        self._dev_weights: torch.Tensor | None = None

    def on_device(self, device: torch.device) -> "FastAUPROEvaluator":
        self._dev_regions = torch.as_tensor(self.region_ids, device=device)
        self._dev_weights = torch.as_tensor(self.weights, device=device)
        return self

    def evaluate(self, maps: torch.Tensor) -> dict[str, float]:
        if self._dev_regions is None or self._dev_weights is None:
            self.on_device(maps.device)
        assert self._dev_regions is not None and self._dev_weights is not None
        device = self._dev_regions.device
        scores = maps.to(device=device, dtype=torch.float32).flatten()
        scores, order = scores.sort(descending=True)
        regions = self._dev_regions[order]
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
        pro = torch.cat((
            torch.zeros(1, device=device, dtype=torch.float64),
            self._dev_weights[regions].cumsum(0)[ties],
        ))

        def _integrate(cap: float) -> float:
            target = torch.tensor(cap, device=device, dtype=fpr.dtype)
            idx = torch.searchsorted(fpr, target, right=True).item() - 1
            x, y = fpr[: idx + 1], pro[: idx + 1]
            area = ((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5).sum()
            width = cap - fpr[idx]
            if width > 0.0 and idx + 1 < len(fpr):
                endpoint = pro[idx] + (pro[idx + 1] - pro[idx]) * width / (fpr[idx + 1] - fpr[idx])
                area = area + width * (pro[idx] + endpoint) * 0.5
            return float(area.item() / cap)

        return {
            "aupro_05": _integrate(0.05),
            "aupro_30": _integrate(0.30),
        }


def evaluate_anomaly_maps(
    labels: np.ndarray,
    masks: np.ndarray,
    maps: torch.Tensor,
    *,
    image_pool_k: int = 502,
    aupro_evaluator: FastAUPROEvaluator | None = None,
    pool_sweep_ks: tuple[int, ...] = (25, 50, 100, 502),
) -> dict[str, float]:
    """Compute full VisA FP-focused metric suite from `(N, H, W)` anomaly maps."""
    if not torch.isfinite(maps).all():
        raise ValueError("Non-finite anomaly maps detected")
    device = maps.device
    ev = aupro_evaluator if aupro_evaluator is not None else FastAUPROEvaluator(masks).on_device(device)
    aupro = ev.evaluate(maps)
    pix = pixel_metrics_device(masks, maps)
    primary_scores = topk_mean_score(maps, image_pool_k).detach().cpu().numpy()
    img = binary_image_metrics(labels, primary_scores)
    box7_scores = max_box_avg_score(maps, k_size=7).detach().cpu().numpy()
    img_box7 = binary_image_metrics(labels, box7_scores)

    out = {
        "pixel_ap_pct": pix["pixel_ap"] * 100.0,
        "pixel_f1_max_pct": pix["pixel_f1_max"] * 100.0,
        "pixel_auroc_pct": pix["pixel_auroc"] * 100.0,
        "aupro_05_pct": aupro["aupro_05"] * 100.0,
        "aupro_30_pct": aupro["aupro_30"] * 100.0,
        "image_auroc_pct": img["image_auroc"] * 100.0,
        "image_ap_pct": img["image_ap"] * 100.0,
        "fpr_at_95tpr_pct": img["fpr_at_95tpr"] * 100.0,
        "i_auroc_box7_pct": img_box7["image_auroc"] * 100.0,
        "fpr95_box7_pct": img_box7["fpr_at_95tpr"] * 100.0,
    }
    for k in pool_sweep_ks:
        s_k = topk_mean_score(maps, k).detach().cpu().numpy()
        im_k = binary_image_metrics(labels, s_k)
        out[f"i_auroc_top{k}_pct"] = im_k["image_auroc"] * 100.0
        out[f"fpr95_top{k}_pct"] = im_k["fpr_at_95tpr"] * 100.0
    return out
