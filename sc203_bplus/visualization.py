"""Normal-quantile operating-point calibration helpers for fair multi-model heatmap visualization."""

from __future__ import annotations

import numpy as np


def calibrate_heatmap_by_normal_quantiles(
    test_map: np.ndarray,
    cal_maps: np.ndarray,
    *,
    low_q: float = 50.0,
    high_q: float = 99.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calibrate raw anomaly map to normal-pixel operating units: z=0 is normal median, z=1 is (100-high_q)% FPR.

    Removes scale mismatch between truncated top-subspace residuals (which grow as columns are dropped)
    and truncated minor-subspace residuals (which shrink as columns are dropped).
    """
    cal_arr = np.asarray(cal_maps, dtype=np.float32)
    test_arr = np.asarray(test_map, dtype=np.float32)
    q_lo = float(np.percentile(cal_arr, low_q))
    q_hi = float(np.percentile(cal_arr, high_q))
    denom = max(q_hi - q_lo, eps)
    return (test_arr - q_lo) / denom


def shared_calibrated_vmax(
    z_maps: list[np.ndarray],
    *,
    q: float = 99.95,
    min_vmax: float = 2.0,
    max_vmax: float = 8.0,
) -> float:
    """Pick one shared per-row upper color bound across models in calibrated normal-quantile units."""
    peaks = [float(np.percentile(np.asarray(z, dtype=np.float32), q)) for z in z_maps]
    return float(np.clip(np.median(peaks), min_vmax, max_vmax))
