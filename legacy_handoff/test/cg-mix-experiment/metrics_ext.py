"""Extended localization and classification metrics for CG-Mix experiments."""

import numpy as np
import torch
from scipy import ndimage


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
    """Fast exact tied-score Pixel AUROC and Pixel AP on GPU/torch."""
    device = maps.device
    y_flat = torch.as_tensor(masks.astype(bool), device=device).reshape(-1)
    s_flat = maps.reshape(-1).double()
    total_pos = int(y_flat.sum().item())
    total_neg = int(y_flat.numel() - total_pos)
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Pixel AUROC/AP requires both foreground and background pixels")

    # Sort on CPU numpy if needed or GPU; test if torch.sort(stable=True) is fast & deterministic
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
    """Exact connected-region AU-PRO at 5%, 10%, 30% FPR for all and Q25-small regions."""

    def __init__(self, masks: np.ndarray, min_small_area: int = 0):
        self.masks = masks.astype(bool)
        self.min_small_area = int(min_small_area)
        region_ids = np.empty(masks.shape, dtype=np.int32)
        offset = 0
        for index, mask in enumerate(masks):
            regions, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
            region_ids[index] = np.where(regions > 0, regions + offset, 0)
            offset += count
        region_ids = region_ids.ravel()
        area = np.bincount(region_ids, minlength=offset + 1)
        if offset < 1 or not area[0]:
            raise ValueError("AUPRO requires anomaly regions and background pixels")
        reg_areas = area[1:]
        eligible = reg_areas >= self.min_small_area if self.min_small_area > 0 else np.ones(offset, dtype=bool)
        if eligible.any():
            q25 = np.quantile(reg_areas[eligible], 0.25)
            small = eligible & (reg_areas <= q25)
        else:
            small = np.zeros(offset, dtype=bool)
        self.small_count = int(small.sum())
        self.region_count = offset
        weights = np.zeros((2, offset + 1), dtype=np.float64)
        weights[0, 1:] = 1.0 / (reg_areas * offset)
        if self.small_count > 0:
            weights[1, 1:] = small / (reg_areas * self.small_count)
        self.weights = weights
        self.region_ids = region_ids
        self.background_count = int(area[0])
        self.device_regions = None
        self.device_weights = None

    def on_device(self, device: torch.device):
        self.device_regions = torch.as_tensor(self.region_ids, device=device)
        self.device_weights = torch.as_tensor(self.weights, device=device)
        return self

    def evaluate_device(self, maps: torch.Tensor) -> dict[str, float | int]:
        if self.device_regions is None:
            raise RuntimeError("Call on_device(device) before evaluate_device")
        maps_t = torch.as_tensor(maps, device=self.device_regions.device)
        scores = maps_t.flatten()
        scores, order = scores.sort(descending=True)
        regions = self.device_regions[order]
        negatives = (regions == 0).cumsum(0, dtype=torch.int32)
        device = scores.device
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
            torch.zeros((2, 1), device=device, dtype=torch.float64),
            self.device_weights[:, regions].cumsum(1)[:, ties],
        ), dim=1)

        def integrate(row, cap):
            target = torch.tensor(cap, device=device, dtype=fpr.dtype)
            index = torch.searchsorted(fpr, target, right=True).item() - 1
            x, y = fpr[: index + 1], row[: index + 1]
            area = ((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5).sum()
            width = cap - fpr[index]
            if index + 1 < len(fpr):
                endpoint = row[index] + (row[index + 1] - row[index]) * width / (fpr[index + 1] - fpr[index])
                area = area + width * (row[index] + endpoint) * 0.5
            return float(area.item() / cap)

        pixel_auroc, pixel_ap = pixel_auroc_and_ap_device(self.masks, maps_t)
        return {
            "small_aupro_05": integrate(overlap[1], 0.05),
            "small_aupro_10": integrate(overlap[1], 0.10),
            "small_aupro_30": integrate(overlap[1], 0.30),
            "aupro_05": integrate(overlap[0], 0.05),
            "aupro_10": integrate(overlap[0], 0.10),
            "aupro_30": integrate(overlap[0], 0.30),
            "pixel_auroc": pixel_auroc,
            "pixel_ap": pixel_ap,
            "regions": self.region_count,
            "small_regions": self.small_count,
        }
