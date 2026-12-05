"""Native-grid patch trace (lint vs clean mat vs normal PCB) and shared-limit foreground comparison visuals."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from .calibration import BoundedConditionalCalibrator
from .foreground import ForegroundMaskModel


def trace_worst_good_native_patches(
    *,
    sample_idx: int,
    raw_map_fine: np.ndarray,
    route_map_fine: np.ndarray,
    fg_mask_fine: np.ndarray,
    fg_model: ForegroundMaskModel,
    cal_unfloored: BoundedConditionalCalibrator,
    cal_floored: BoundedConditionalCalibrator,
    cal_shift: BoundedConditionalCalibrator,
) -> list[dict]:
    """Print exact native `56x56` patch trace comparing:
      1. Peak background hotspot (e.g., lint on mat in GOOD #81),
      2. Median clean background mat patch,
      3. Peak normal foreground patch (on PCB/object),
      4. Median normal foreground patch.
    """
    r_hw = np.asarray(raw_map_fine, dtype=np.float32)
    rt_hw = np.asarray(route_map_fine, dtype=np.int64)
    fg_hw = np.asarray(fg_mask_fine, dtype=bool)
    bg_hw = ~fg_hw

    def _row(label: str, y: int, x: int) -> dict:
        k = int(rt_hw[y, x])
        val = float(r_hw[y, x])
        su = cal_unfloored.stats
        sf = cal_floored.stats
        ss = cal_shift.stats
        z_unfl = (val - float(su.eff_center[k])) / max(float(su.eff_spread[k]), 1e-5)
        z_fl = (val - float(sf.eff_center[k])) / max(float(sf.eff_spread[k]), 1e-5)
        z_sh = (val - float(ss.eff_center[k])) / max(float(ss.eff_spread[k]), 1e-5)
        return {
            "sample_idx": int(sample_idx),
            "patch_role": label,
            "y": int(y),
            "x": int(x),
            "route": k,
            "is_bg_route": int(fg_model.bg_routes[k]),
            "in_fg_mask": int(fg_hw[y, x]),
            "raw_residual": round(val, 4),
            "q50_k": round(float(sf.q50[k]), 4),
            "q95_minus_q50_k": round(float(sf.raw_spread[k]), 4),
            "eff_spread_floored": round(float(sf.eff_spread[k]), 4),
            "floor_hit": int(sf.floor_hit[k]),
            "z_unfloored": round(z_unfl, 3),
            "z_floored": round(z_fl, 3),
            "z_shift": round(z_sh, 3),
        }

    rows: list[dict] = []
    if bg_hw.any():
        bg_coords = np.argwhere(bg_hw)
        bg_vals = r_hw[bg_hw]
        p_max = bg_coords[int(np.argmax(bg_vals))]
        p_med = bg_coords[int(np.argsort(bg_vals)[len(bg_vals) // 2])]
        rows.append(_row("bg_peak_lint", int(p_max[0]), int(p_max[1])))
        rows.append(_row("bg_median_mat", int(p_med[0]), int(p_med[1])))
    if fg_hw.any():
        fg_coords = np.argwhere(fg_hw)
        fg_vals = r_hw[fg_hw]
        f_max = fg_coords[int(np.argmax(fg_vals))]
        f_med = fg_coords[int(np.argsort(fg_vals)[len(fg_vals) // 2])]
        rows.append(_row("fg_peak_object", int(f_max[0]), int(f_max[1])))
        rows.append(_row("fg_median_object", int(f_med[0]), int(f_med[1])))
    return rows


def save_shared_limit_fg_grid(
    out_path: Path,
    *,
    category: str,
    image_paths: list[Path],
    gt_masks: np.ndarray,
    labels: np.ndarray,
    fg_masks_up: np.ndarray,
    named_calibrated_maps: dict[str, np.ndarray],
    raw_baseline_maps: np.ndarray | None = None,
    forced_good_idx: int | None = None,
    n_worst_good: int = 3,
    n_hard_anom: int = 3,
) -> Path:
    """Save side-by-side comparison using SHARED color limits `[0, vmax]` across all calibrated/masked columns
    so visual brightness directly reflects true score suppression (no independent-color-limit distortion!).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cal_names = list(named_calibrated_maps.keys())
    if not cal_names:
        raise ValueError("named_calibrated_maps must be nonempty")
    ref_maps = np.asarray(named_calibrated_maps[cal_names[0]], dtype=np.float32)

    good_idx = np.flatnonzero(labels == 0)
    anom_idx = np.flatnonzero(labels == 1)

    chosen: list[tuple[int, str]] = []
    seen: set[int] = set()
    if forced_good_idx is not None and 0 <= forced_good_idx < len(labels):
        chosen.append((int(forced_good_idx), f"GOOD #{forced_good_idx} (traced)"))
        seen.add(int(forced_good_idx))

    if good_idx.size > 0:
        g_flat = ref_maps[good_idx].reshape(good_idx.size, -1)
        g_top = np.partition(g_flat, -502, axis=1)[:, -502:].mean(axis=1)
        for i in good_idx[np.argsort(-g_top)]:
            if len(chosen) >= n_worst_good:
                break
            if int(i) not in seen:
                chosen.append((int(i), f"GOOD #{int(i)} (worst FP)"))
                seen.add(int(i))

    if anom_idx.size > 0:
        areas = gt_masks[anom_idx].reshape(anom_idx.size, -1).sum(axis=1)
        valid = anom_idx[areas > 0]
        valid_areas = areas[areas > 0]
        for j in np.argsort(valid_areas)[:n_hard_anom]:
            i = int(valid[j])
            chosen.append((i, f"ANOM #{i} ({int(valid_areas[j])}px)"))

    # Shared color ceiling across ALL calibrated/masked variants: 99.8th pct of unmasked calibrated good pixels (or 3.0)
    shared_vmax = float(max(2.0, np.quantile(np.maximum(ref_maps[good_idx], 0.0), 0.998))) if good_idx.size > 0 else 3.0
    if raw_baseline_maps is not None and good_idx.size > 0:
        rb = np.asarray(raw_baseline_maps, dtype=np.float32)
        rb_p50 = float(np.quantile(rb[good_idx], 0.50))
        rb_p99 = max(float(np.quantile(rb[good_idx], 0.99)) - rb_p50, 1e-6)
    else:
        rb = None
        rb_p50 = 0.0
        rb_p99 = 1.0

    extra_cols = 2 + (1 if rb is not None else 0)
    n_cols = extra_cols + len(cal_names)
    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows), dpi=140)
    if n_rows == 1:
        axes = axes[None, :]

    for r_i, (s_idx, row_lbl) in enumerate(chosen):
        with Image.open(image_paths[s_idx]) as im:
            rgb = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
        gt = gt_masks[s_idx]
        fg = fg_masks_up[s_idx] >= 0.5

        ax0 = axes[r_i, 0]
        ax0.imshow(rgb)
        ax0.contour(fg.astype(np.float32), levels=[0.5], colors=["#ffdd00"], linewidths=0.9)
        if gt.any():
            ax0.contour(gt.astype(np.float32), levels=[0.5], colors=["#00ffcc"], linewidths=1.1)
        ax0.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold")
        if r_i == 0:
            ax0.set_title("RGB + FG(yel) + GT(cya)", fontsize=8)
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1 = axes[r_i, 1]
        ax1.imshow(fg.astype(np.float32) * 0.35 + gt.astype(np.float32) * 0.65, cmap="viridis", vmin=0, vmax=1)
        if r_i == 0:
            ax1.set_title("FG Mask & GT", fontsize=8)
        ax1.set_xticks([]); ax1.set_yticks([])

        col_ptr = 2
        if rb is not None:
            axr = axes[r_i, col_ptr]
            zr = np.clip((rb[s_idx] - rb_p50) / rb_p99, 0.0, 2.5)
            axr.imshow(zr, cmap="inferno", vmin=0.0, vmax=2.5)
            if gt.any():
                axr.contour(gt.astype(np.float32), levels=[0.5], colors=["#00ffcc"], linewidths=0.9)
            if r_i == 0:
                axr.set_title("Raw B+ (norm z)", fontsize=8)
            axr.set_xticks([]); axr.set_yticks([])
            col_ptr += 1

        for c_i, name in enumerate(cal_names):
            ax = axes[r_i, col_ptr + c_i]
            arr = np.clip(np.maximum(named_calibrated_maps[name][s_idx], 0.0), 0.0, shared_vmax)
            ax.imshow(arr, cmap="inferno", vmin=0.0, vmax=shared_vmax)
            if gt.any():
                ax.contour(gt.astype(np.float32), levels=[0.5], colors=["#00ffcc"], linewidths=0.9)
            if r_i == 0:
                ax.set_title(name, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        f"VisA/{category} — Shared-Limit Calibrated & FG-Attenuated Maps (shared [0, {shared_vmax:.2f}])",
        fontsize=10.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
