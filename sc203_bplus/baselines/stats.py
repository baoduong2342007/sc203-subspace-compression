"""Class-level statistics for the SC203 baseline package (numpy + stdlib only, no scipy).

All procedures operate on PAIRED per-class deltas d_c = metric_a(c) - metric_b(c) (pp) and the
locked Stage-0 aggregation: equal-dataset macro 0.5 * mean(MVTec-15) + 0.5 * mean(VisA-12).

- stratified_bca_ci: stratified paired class bootstrap (resample classes within each dataset)
  with bias-corrected and accelerated (BCa) percentile interval; jackknife acceleration.
- stratified_sign_flip_p: exact-in-distribution sign-flip permutation test (two-sided).
- win_tie_loss: counts with a +/- deadzone (default 0.50 pp, the locked equivalence margin).
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

_ND = NormalDist()
EQUIV_MARGIN_PP = 0.50


def strata_macro(d_by_stratum: list[np.ndarray], weights: list[float] | None = None) -> float:
    """Weighted mean of per-stratum means (default equal weights)."""
    if weights is None:
        weights = [1.0 / len(d_by_stratum)] * len(d_by_stratum)
    return float(sum(w * float(np.mean(d)) for w, d in zip(weights, d_by_stratum, strict=True)))


def _boot_replicates(d_by_stratum: list[np.ndarray], weights: list[float], n_boot: int, rng: np.random.Generator) -> np.ndarray:
    reps = np.zeros(n_boot, dtype=np.float64)
    for w, d in zip(weights, d_by_stratum, strict=True):
        n = d.shape[0]
        idx = rng.integers(0, n, size=(n_boot, n))
        reps += w * d[idx].mean(axis=1)
    return reps


def stratified_acceleration(d_by_stratum: list[np.ndarray], weights: list[float]) -> float:
    """BCa acceleration for a weighted sum of stratum means (Davison & Hinkley 1997, eq. 5.28).

    Empirical influence of class i in stratum s: L_si = w_s * (d_si - mean_s);
    a = sum_s n_s^-3 sum_i L_si^3 / (6 * (sum_s n_s^-2 sum_i L_si^2)^1.5).
    For a single stratum this equals the classical jackknife acceleration of the mean.
    """
    num, den = 0.0, 0.0
    for w, d in zip(weights, d_by_stratum, strict=True):
        n = d.shape[0]
        if n < 2:
            continue
        infl = w * (d - d.mean())
        num += float(np.sum(infl ** 3)) / n ** 3
        den += float(np.sum(infl ** 2)) / n ** 2
    return num / (6.0 * den ** 1.5) if den > 0 else 0.0


def _validate_strata(d_by_stratum: list[np.ndarray]) -> list[np.ndarray]:
    if not d_by_stratum:
        raise ValueError("At least one stratum is required")
    cleaned = [np.asarray(d, dtype=np.float64).ravel() for d in d_by_stratum]
    if any(d.size == 0 for d in cleaned):
        raise ValueError("Every stratum needs at least one paired delta")
    if any(not np.all(np.isfinite(d)) for d in cleaned):
        raise ValueError("Paired deltas must all be finite (no NaN or Inf)")
    return cleaned


def stratified_bca_ci(
    d_by_stratum: list[np.ndarray],
    *,
    weights: list[float] | None = None,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20308,
) -> dict[str, float | str]:
    """Stratified paired class bootstrap with BCa interval for the weighted macro of deltas."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    d_by_stratum = _validate_strata(d_by_stratum)
    if weights is None:
        weights = [1.0 / len(d_by_stratum)] * len(d_by_stratum)
    theta = strata_macro(d_by_stratum, weights)
    rng = np.random.default_rng(seed)
    reps = _boot_replicates(d_by_stratum, weights, n_boot, rng)

    lo_p, hi_p = alpha / 2.0, 1.0 - alpha / 2.0
    perc = (float(np.quantile(reps, lo_p)), float(np.quantile(reps, hi_p)))
    prop = (np.sum(reps < theta) + 0.5 * np.sum(reps == theta)) / float(n_boot)
    method = "bca"
    if prop <= 0.0 or prop >= 1.0 or np.allclose(reps, reps[0]):
        # Degenerate bootstrap distribution: fall back to plain percentile interval
        ci = perc
        method = "percentile_fallback"
        z0 = float("nan")
        acc = float("nan")
    else:
        z0 = _ND.inv_cdf(float(prop))
        acc = stratified_acceleration(d_by_stratum, weights)
        bounds = []
        for p in (lo_p, hi_p):
            zp = _ND.inv_cdf(p)
            denom = 1.0 - acc * (z0 + zp)
            # denom <= 0 only under extreme acceleration: the BCa level saturates at the boundary
            adj = _ND.cdf(z0 + (z0 + zp) / denom) if denom > 0 else (1.0 if (z0 + zp) > 0 else 0.0)
            bounds.append(float(np.quantile(reps, min(max(adj, 0.0), 1.0))))
        ci = (bounds[0], bounds[1])
    return {
        "theta_pp": theta,
        "boot_mean_pp": float(reps.mean()),
        "ci_low_pp": ci[0],
        "ci_high_pp": ci[1],
        "pct_ci_low_pp": perc[0],
        "pct_ci_high_pp": perc[1],
        "z0": z0,
        "acceleration": acc,
        "method": method,
        "n_boot": int(n_boot),
    }


def stratified_sign_flip_p(
    d_by_stratum: list[np.ndarray],
    *,
    weights: list[float] | None = None,
    n_flip: int = 10_000,
    seed: int = 20309,
) -> float:
    """Two-sided Monte Carlo sign-flip permutation p-value for H0: deltas symmetric around 0 (per class)."""
    if n_flip < 1:
        raise ValueError("n_flip must be >= 1")
    d_by_stratum = _validate_strata(d_by_stratum)
    if weights is None:
        weights = [1.0 / len(d_by_stratum)] * len(d_by_stratum)
    t_obs = abs(strata_macro(d_by_stratum, weights))
    rng = np.random.default_rng(seed)
    stat = np.zeros(n_flip, dtype=np.float64)
    for w, d in zip(weights, d_by_stratum, strict=True):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flip, d.shape[0]))
        stat += w * (signs * d[None, :]).mean(axis=1)
    exceed = int(np.sum(np.abs(stat) >= t_obs - 1e-12))
    return float((1 + exceed) / (n_flip + 1))


def win_tie_loss(deltas: np.ndarray, margin: float = EQUIV_MARGIN_PP) -> tuple[int, int, int]:
    d = np.asarray(deltas, dtype=np.float64).ravel()
    return int(np.sum(d > margin)), int(np.sum(np.abs(d) <= margin)), int(np.sum(d < -margin))


def verdict_from_ci(lo: float, hi: float, margin: float = EQUIV_MARGIN_PP) -> str:
    """Locked Stage-0 vocabulary applied to any CI (strict inequalities, before rounding)."""
    if lo > margin:
        return "WIN"
    if hi < -margin:
        return "LOSS"
    if lo >= -margin and hi <= margin:
        return "EQUIV"
    return "INCONCLUSIVE"
