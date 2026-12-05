"""FP tail diagnostics: border-ring artifact audit, normal-vs-defect overlap, and comparison visualizations."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch


def border_artifact_audit(
    good_maps: np.ndarray | torch.Tensor,
    *,
    border_width: int = 1,
    topk_per_image: int = 100,
) -> dict[str, float]:
    """Measure whether top-k highest normal pixels disproportionately cluster in the outermost border ring.

    Works on BOTH native patch grids (`border_width=1`, e.g. `28x28` or `56x56`) and
    upsampled evaluation maps (`border_width=16` on `224x224`).
    """
    arr = good_maps.detach().cpu().numpy() if isinstance(good_maps, torch.Tensor) else np.asarray(good_maps)
    arr = arr.astype(np.float64)
    if arr.ndim != 3 or arr.shape[0] == 0:
        raise ValueError(f"Expected (N, H, W) good maps, got {arr.shape}")
    n_imgs, h, w = arr.shape
    bw = max(1, min(int(border_width), min(h, w) // 2))

    ring = np.zeros((h, w), dtype=bool)
    ring[:bw, :] = True
    ring[-bw:, :] = True
    ring[:, :bw] = True
    ring[:, -bw:] = True
    ring_flat = ring.ravel()
    ring_area_frac = float(ring.mean())

    flat = arr.reshape(n_imgs, -1)
    k = min(max(1, int(topk_per_image)), flat.shape[1])
    top_idx = np.argpartition(flat, -k, axis=1)[:, -k:]
    in_ring = ring_flat[top_idx].mean()

    border_vals = arr[:, ring]
    interior_vals = arr[:, ~ring] if (~ring).any() else arr[:, ring]
    return {
        "height": float(h),
        "width": float(w),
        "border_width": float(bw),
        "ring_area_frac": ring_area_frac,
        "topk_in_ring_frac": float(in_ring),
        "border_enrichment_ratio": float(in_ring / max(ring_area_frac, 1e-12)),
        "border_p99": float(np.quantile(border_vals, 0.99)),
        "interior_p99": float(np.quantile(interior_vals, 0.99)),
        "border_max_median": float(np.median(border_vals.max(axis=1))),
        "interior_max_median": float(np.median(interior_vals.max(axis=1))),
    }


def normal_defect_tail_audit(
    masks: np.ndarray,
    maps: np.ndarray | torch.Tensor,
) -> dict[str, float]:
    """Quantify normal upper-tail vs defect overlap (the direct driver of Pixel AP & FPR)."""
    arr = maps.detach().cpu().numpy() if isinstance(maps, torch.Tensor) else np.asarray(maps)
    arr = arr.astype(np.float64)
    m = np.asarray(masks, dtype=bool)
    norm_vals = arr[~m]
    def_vals = arr[m]
    if norm_vals.size == 0 or def_vals.size == 0:
        raise ValueError("Tail audit requires both normal and defect pixels")

    nq = np.quantile(norm_vals, [0.50, 0.95, 0.99, 0.999, 0.9995])
    dq = np.quantile(def_vals, [0.10, 0.25, 0.50, 0.75, 0.90])
    # Fraction of normal pixels exceeding the median defect score (lower is dramatically better!)
    norm_above_def_median = float((norm_vals >= dq[2]).mean())
    return {
        "norm_p50": float(nq[0]),
        "norm_p95": float(nq[1]),
        "norm_p99": float(nq[2]),
        "norm_p999": float(nq[3]),
        "norm_p9995": float(nq[4]),
        "def_p10": float(dq[0]),
        "def_p25": float(dq[1]),
        "def_p50": float(dq[2]),
        "def_p75": float(dq[3]),
        "def_p90": float(dq[4]),
        "norm_frac_above_def_median_pct": norm_above_def_median * 100.0,
        "tail_gap_def50_minus_norm999": float(dq[2] - nq[3]),
    }


def route_tail_audit(
    scores_flat: np.ndarray | torch.Tensor,
    route_ids: np.ndarray | torch.Tensor,
    num_routes: int,
) -> list[dict[str, float]]:
    """Audit per-route normal 50th/95th/99th percentiles to verify normal-part tail equalization."""
    s = scores_flat.detach().cpu().numpy() if isinstance(scores_flat, torch.Tensor) else np.asarray(scores_flat)
    r = route_ids.detach().cpu().numpy() if isinstance(route_ids, torch.Tensor) else np.asarray(route_ids)
    rows: list[dict[str, float]] = []
    for k in range(num_routes):
        sub = s[r == k]
        if sub.size == 0:
            rows.append({"route": float(k), "count": 0.0, "p50": float("nan"), "p95": float("nan"), "p99": float("nan")})
        else:
            q50, q95, q99 = np.quantile(sub, [0.50, 0.95, 0.99])
            rows.append({"route": float(k), "count": float(sub.size), "p50": float(q50), "p95": float(q95), "p99": float(q99)})
    return rows


def save_fp_comparison_grid(
    out_path: Path,
    *,
    category: str,
    image_paths: list[Path],
    masks: np.ndarray,
    labels: np.ndarray,
    named_maps: dict[str, np.ndarray],
    n_worst_good: int = 3,
    n_hard_anom: int = 3,
    baseline_name: str | None = None,
) -> Path:
    """Save a crisp side-by-side PNG comparing baseline vs upgraded models on worst good FPs & tiny defects.

    Each model column is independently normalized by its own normal-test 99th percentile (`z = (m - p50_g) / (p99_g - p50_g)`)
    so visual brightness directly reflects false-positive suppression at matched 1% normal FPR!
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    names = list(named_maps.keys())
    if not names:
        raise ValueError("named_maps must be nonempty")
    ref_name = baseline_name if (baseline_name in named_maps) else names[0]
    ref_maps = np.asarray(named_maps[ref_name], dtype=np.float32)

    good_idx = np.flatnonzero(labels == 0)
    anom_idx = np.flatnonzero(labels == 1)

    # Pick worst normal images (highest top-100 score under baseline) + smallest defects
    chosen: list[tuple[int, str]] = []
    if good_idx.size > 0:
        g_flat = ref_maps[good_idx].reshape(good_idx.size, -1)
        g_top = np.partition(g_flat, -100, axis=1)[:, -100:].mean(axis=1)
        worst_g = good_idx[np.argsort(-g_top)[:n_worst_good]]
        for i in worst_g:
            chosen.append((int(i), f"GOOD #{i} (worst FP)"))
    if anom_idx.size > 0:
        areas = masks[anom_idx].reshape(anom_idx.size, -1).sum(axis=1)
        # Pick smallest non-empty defects
        valid = anom_idx[areas > 0]
        valid_areas = areas[areas > 0]
        order = np.argsort(valid_areas)[:n_hard_anom]
        for j in order:
            i = int(valid[j])
            chosen.append((i, f"ANOM #{i} ({int(valid_areas[j])}px)"))

    # Compute per-model normal-calibrated scale [p50, p99]
    norm_stats: dict[str, tuple[float, float]] = {}
    for name, amap in named_maps.items():
        g_vals = np.asarray(amap, dtype=np.float32)[labels == 0]
        p50 = float(np.quantile(g_vals, 0.50))
        p99 = float(np.quantile(g_vals, 0.99))
        norm_stats[name] = (p50, max(p99 - p50, 1e-6))

    n_rows = len(chosen)
    n_cols = 2 + len(names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 2.7 * n_rows), dpi=140)
    if n_rows == 1:
        axes = axes[None, :]

    for r_i, (sample_idx, row_label) in enumerate(chosen):
        with Image.open(image_paths[sample_idx]) as im:
            rgb = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
        gt = masks[sample_idx]

        ax0 = axes[r_i, 0]
        ax0.imshow(rgb)
        if gt.any():
            ax0.contour(gt.astype(np.float32), levels=[0.5], colors=["#00ff88"], linewidths=1.2)
        ax0.set_ylabel(row_label, fontsize=9, fontweight="bold")
        if r_i == 0:
            ax0.set_title("RGB + GT", fontsize=9)
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1 = axes[r_i, 1]
        ax1.imshow(gt, cmap="gray", vmin=0, vmax=1)
        if r_i == 0:
            ax1.set_title("GT Mask", fontsize=9)
        ax1.set_xticks([]); ax1.set_yticks([])

        for c_i, name in enumerate(names):
            p50, spread = norm_stats[name]
            z = (np.asarray(named_maps[name][sample_idx], dtype=np.float32) - p50) / spread
            ax = axes[r_i, 2 + c_i]
            ax.imshow(np.clip(z, 0.0, 2.5), cmap="inferno", vmin=0.0, vmax=2.5)
            if gt.any():
                ax.contour(gt.astype(np.float32), levels=[0.5], colors=["#00ffcc"], linewidths=0.9)
            if r_i == 0:
                ax.set_title(name, fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"VisA/{category} — Normal-Calibrated z Maps (z=1.0 @ 1% normal FPR, clip [0, 2.5])", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
