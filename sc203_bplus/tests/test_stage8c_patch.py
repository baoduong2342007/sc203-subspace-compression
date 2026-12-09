"""Unit tests for Stage 8C Patch (Tight Binary-Search RP-PCA & Small-AUPRO@5% Bootstrap)."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from sc203_bplus.metrics import ExtendedLocalization, _integrate_pro_batch
from sc203_bplus.runners.stage8c_patch import (
    _fast_small_q25_aupro_curve_per_image,
    compute_category_small_aupro_bootstrap_vectors,
    encode_rp_pca_bank_tight,
)
from sc203_bplus.stage8_baselines import (
    encode_rp_pca_bank,
    load_rp_pca_bank,
    score_rp_pca_bank,
)


def _make_flat_spectrum_tokens(n_imgs: int, h: int, w: int, dim: int, seed: int) -> torch.Tensor:
    """Synthetic tokens with flat DINOv2-like spectrum (k_top ~ 0.75 * D, k_minor ~ 0.25 * D)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = n_imgs * h * w
    # Singular values decaying gently so 99% variance requires ~75% of dimensions
    sv = torch.linspace(1.0, 0.22, dim, dtype=torch.float32)
    z = torch.randn((n, dim), generator=g, dtype=torch.float32) * sv[None, :]
    return z.reshape(n_imgs, h * w, dim)


def test_rp_pca_tight_fills_budget_and_beats_or_matches_orig_drp() -> None:
    """Verify binary-search RP-PCA strictly respects byte cap and uses substantially more budget than orig."""
    dev = torch.device("cpu")
    t0 = _make_flat_spectrum_tokens(6, 8, 8, 192, seed=101)
    t1 = _make_flat_spectrum_tokens(6, 12, 12, 192, seed=102)
    cap = 16_384  # 16 KiB cap where D=192 adaptive minor easily leaves headroom

    orig = encode_rp_pca_bank([t0, t1], budget_bytes=cap, device=dev)
    tight = encode_rp_pca_bank_tight([t0, t1], budget_bytes=cap, device=dev)

    assert tight["feasible"] is True
    assert tight["raw_bytes"] <= cap
    assert tight["slack_bytes"] == cap - tight["raw_bytes"] >= 0
    assert tight["d_rp_per_scale"][0] >= orig["d_rp_per_scale"][0]
    assert tight["raw_bytes"] >= orig["raw_bytes"]

    # Decoder roundtrip & finite scoring
    ld = load_rp_pca_bank(tight["payload"], dev)
    sc, mp = score_rp_pca_bank([t0[:2], t1[:2]], ld, dev)
    assert sc.shape == (2,)
    assert mp.shape == (2, 224, 224)
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()


def test_rp_pca_tight_strict_cap_at_very_small_budget() -> None:
    """Even under tight budget forcing reduction below initial guess, raw_bytes <= cap holds."""
    dev = torch.device("cpu")
    t0 = _make_flat_spectrum_tokens(4, 8, 8, 128, seed=201)
    t1 = _make_flat_spectrum_tokens(4, 8, 8, 128, seed=202)
    cap = 4_096

    tight = encode_rp_pca_bank_tight([t0, t1], budget_bytes=cap, device=dev)
    assert tight["feasible"] is True
    assert tight["raw_bytes"] <= cap
    assert tight["d_rp_per_scale"][0] == tight["d_rp_per_scale"][1]


def test_small_q25_aupro_bootstrap_matches_extended_localization() -> None:
    """Identity-weight integration of `_fast_small_q25_aupro_curve_per_image` matches ExtendedLocalization."""
    rng = np.random.default_rng(77)
    n_imgs, h, w = 12, 32, 32
    masks = np.zeros((n_imgs, h, w), dtype=bool)
    labels = np.zeros(n_imgs, dtype=np.int64)
    # Create regions of varying areas (4, 9, 16, 25, 36, 49 px) across anomalous images
    for i in range(6):
        labels[i] = 1
        sz = 2 + i  # areas: 4, 9, 16, 25, 36, 49 -> Q25 = 10.75 -> 2 small regions (4, 9)
        masks[i, 4 : 4 + sz, 4 : 4 + sz] = True

    maps_a = rng.normal(0.0, 1.0, size=(n_imgs, h, w)).astype(np.float32)
    maps_a[masks] += 2.2
    maps_b = rng.normal(0.0, 1.0, size=(n_imgs, h, w)).astype(np.float32)
    maps_b[masks] += 1.6

    ev = ExtendedLocalization(masks).on_device(torch.device("cpu"))
    exact_a = float(ev.evaluate_device(torch.from_numpy(maps_a))["small_aupro_05"]) * 100.0
    exact_b = float(ev.evaluate_device(torch.from_numpy(maps_b))["small_aupro_05"]) * 100.0

    bg_c, tot_b, ov_r, rc, sm_cnt = _fast_small_q25_aupro_curve_per_image(masks, maps_a, fpr_cap=0.05, n_bins=512)
    assert sm_cnt == ev.small_count == 2
    id_w = np.ones((1, n_imgs), dtype=np.float64)
    approx_a = float(_integrate_pro_batch(bg_c, tot_b, ov_r, rc, id_w, fpr_cap=0.05)[0]) * 100.0
    assert abs(approx_a - exact_a) < 0.25, f"Mismatch: approx={approx_a:.3f} vs exact={exact_a:.3f}"

    # Full paired bootstrap call runs cleanly and yields finite mean close to exact delta
    bv = compute_category_small_aupro_bootstrap_vectors(
        "synth", "cat", masks, labels,
        {"a": maps_a, "b": maps_b},
        [{"name": "a_vs_b", "tag_a": "a", "tag_b": "b"}],
        n_resamples=200,
    )
    assert bv["small_q25_region_count"] == 2
    deltas = bv["deltas"]["a_vs_b"]
    fin = deltas[np.isfinite(deltas)]
    assert fin.size > 100
    assert abs(float(np.mean(fin)) - (exact_a - exact_b)) < 5.0


def test_stage8c_stratified_class_stats_call_signature() -> None:
    """Verify exact Stage 8C call signature for stratified_class_level_inference."""
    from sc203_bplus.stage8_mechanisms import stratified_class_level_inference

    mv = {f"mvtec_ad/c{i}": 0.8 + 0.05 * i for i in range(15)}
    vi = {f"visa/v{i}": 0.6 + 0.04 * i for i in range(12)}
    res = stratified_class_level_inference(
        {"mvtec_ad": mv, "visa": vi},
        stratum_weights={"mvtec_ad": 0.5, "visa": 0.5},
        n_resamples=200,
        seed=20308,
    )
    assert "obs_weighted_mean_pp" in res
    assert res["obs_weighted_mean_pp"] > 0.5


def test_stage8_runners_untouched_by_stage8c() -> None:
    """Ensure Stage 8 & 8B runners remain bit-for-bit identical to their locked Colab hashes."""
    pkg = Path(__file__).resolve().parents[1]
    s8_sha = sha256((pkg / "runners" / "stage8_paper_closure.py").read_bytes()).hexdigest()
    s8b_sha = sha256((pkg / "runners" / "stage8_cross_family.py").read_bytes()).hexdigest()
    assert s8_sha == "b4fdec2e74d0ecefab9c0dd9e2f03294c143d944ceffca93c7f6e13c4e3a2e1a"
    assert s8b_sha == "530b4fe7e9ea864f05612fefee012c866cb2bbc1047c2667d65c090b960b4d90"
