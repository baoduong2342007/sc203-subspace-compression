"""Unit tests for visa_v2_fg_lab:
- Floored (alpha=0.5) & shift-only conditional calibration bounds & floor_hit diagnostics
- Unsupervised DINOv2 FG masker (PC1-Otsu sign orientation + border-route conservative fusion + PCB occupancy prior)
- Codex positive-part soft/hard attenuation (negative scores never raised!)
- Background FP mass & GT connected-region-loss audit
- Native worst-good patch trace + position-aware 3x3-pooled Coreset kNN
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from visa_v2_fg_lab.calibration import BoundedConditionalCalibrator, KMeansRouter
from visa_v2_fg_lab.detectors import GlobalPCADetector, StratifiedCoresetKNNDetector
from visa_v2_fg_lab.diagnostics import trace_worst_good_native_patches
from visa_v2_fg_lab.foreground import (
    ForegroundMaskModel,
    apply_foreground_attenuation,
    audit_foreground_and_background_fps,
    upsample_foreground_masks,
)


def test_floored_and_shift_calibration_bounds_tight_bg_cluster():
    rng = np.random.default_rng(0)
    # Route 0 (tight background mat): scores ~ 0.05 +- 0.002 -> tiny raw spread
    # Route 1 (foreground PCB): scores ~ 1.50 +- 0.40 -> large spread
    n_cal, h, w = 20, 8, 8
    routes = np.zeros((n_cal, h, w), dtype=np.int64)
    routes[:, 2:6, 2:6] = 1
    scores = np.where(routes == 0, rng.normal(0.05, 0.002, (n_cal, h, w)), rng.normal(1.50, 0.40, (n_cal, h, w)))

    c_unfl = BoundedConditionalCalibrator.fit(scores, routes, num_routes=2, mode="upper95_unfloored")
    c_fl = BoundedConditionalCalibrator.fit(scores, routes, num_routes=2, mode="upper95_floored", floor_alpha=0.5)
    c_sh = BoundedConditionalCalibrator.fit(scores, routes, num_routes=2, mode="upper95_shift")

    # Tight background route 0 MUST trigger floor_hit and get slope bounded by <= 2 / d_star!
    assert bool(c_fl.stats.floor_hit[0]) is True
    assert c_fl.stats.eff_spread[0] >= 0.5 * c_fl.stats.pooled_spread - 1e-6

    # Evaluate a background lint spike of raw score 0.8 on route 0
    lint = torch.tensor([[[0.8]]])
    r0 = torch.tensor([[[0]]], dtype=torch.long)
    z_unfl = float(c_unfl.transform(lint, r0).item())
    z_fl = float(c_fl.transform(lint, r0).item())
    z_sh = float(c_sh.transform(lint, r0).item())
    # Unfloored explodes (>100), floored stays dramatically bounded (< 3.0), shift-only stays small!
    assert z_unfl > 50.0
    assert z_fl < 5.0
    assert z_sh < 3.0


def test_unsupervised_fg_mask_separates_object_and_preserves_missing_piece_via_occupancy():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    # Build 12 synthetic 12x12 images: outer mat = vector e0 + tiny noise, inner 6x6 PCB = vector e1 + tiny noise
    build = 0.05 * torch.randn(12, 12, 12, 16)
    build[:, :, :, 0] += 1.0
    build[:, 3:9, 3:9, 0] -= 1.0
    build[:, 3:9, 3:9, 1] += 2.0

    router = KMeansRouter.fit(build, dev, num_clusters=4, seed=0)
    fg_model = ForegroundMaskModel.fit(build, router, dev, dilate_patches=1, use_occupancy_prior=True, seed=0)
    assert fg_model.border_median_pc1 < fg_model.interior_median_pc1
    assert fg_model.bg_routes.any()

    # Test image 0: normal PCB + white lint speck at corner (0, 0) in background!
    # Test image 1: missing component inside PCB (patch (5, 5) replaced with background mat e0!)
    test = build[:2].clone()
    test[0, 0, 0, :] = 0.0
    test[0, 0, 0, 2] = 0.5  # lint near corner
    test[1, 5, 5, :] = build[0, 0, 1, :]  # missing piece exposes mat at (5, 5)

    masks = fg_model.predict_native_masks(test, router, dev)
    # Center of PCB is foreground, clean mat far from PCB is background
    assert bool(masks[0, 6, 6]) is True
    assert bool(masks[0, 0, 11]) is False
    # Missing-piece location (5, 5) inside PCB MUST remain foreground thanks to closing + occupancy prior!
    assert bool(masks[1, 5, 5]) is True


def test_positive_part_attenuation_never_raises_negative_scores():
    # Negative calibrated score (-2.0) in background must stay 0.0, NOT become -0.4 > -2.0!
    m = torch.tensor([[[-2.0, 5.0], [1.0, 4.0]]])
    fg = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])

    a_ctrl = apply_foreground_attenuation(m, fg, gamma=1.0)
    a_soft = apply_foreground_attenuation(m, fg, gamma=0.2)
    a_hard = apply_foreground_attenuation(m, fg, gamma=0.0)

    assert float(a_ctrl[0, 0, 0]) == pytest.approx(0.0)
    assert float(a_soft[0, 0, 0]) == pytest.approx(0.0)
    assert float(a_soft[0, 0, 1]) == pytest.approx(1.0)   # 5.0 * 0.2
    assert float(a_hard[0, 0, 1]) == pytest.approx(0.0)   # 5.0 * 0.0
    assert float(a_soft[0, 1, 1]) == pytest.approx(4.0)   # FG untouched
    assert float(a_hard[0, 1, 1]) == pytest.approx(4.0)   # FG untouched


def test_fg_audit_counts_bg_driven_good_and_lost_gt_regions():
    labels = np.array([0, 0, 1], dtype=np.int64)
    gt = np.zeros((3, 32, 32), dtype=bool)
    gt[2, 12:16, 12:16] = True  # Region 1: INSIDE FG
    gt[2, 1:3, 1:3] = True      # Region 2: ENTIRELY OUTSIDE FG!

    fg = np.zeros((3, 32, 32), dtype=np.float32)
    fg[:, 8:24, 8:24] = 1.0

    unm = np.zeros((3, 32, 32), dtype=np.float32)
    unm[0, 0:6, 0:6] = 10.0     # GOOD #0 worst FP is 100% in background!
    unm[1, 12:16, 12:16] = 1.0  # GOOD #1 low foreground noise
    att = apply_foreground_attenuation(torch.as_tensor(unm), torch.as_tensor(fg), gamma=0.2).numpy()

    aud = audit_foreground_and_background_fps(
        labels=labels, gt_masks=gt, unmasked_pos_maps=unm, attenuated_maps=att, fg_masks_up=fg, topk_pixels=36,
    )
    assert aud["worst_good_sample_idx"] == 0.0
    assert aud["worst_good_bg_mass_pct"] == pytest.approx(100.0)
    assert aud["gt_regions_total"] == 2.0
    assert aud["gt_regions_entirely_outside"] == 1.0


def test_native_trace_and_position_aware_coreset():
    torch.manual_seed(3)
    dev = torch.device("cpu")
    build = 0.05 * torch.randn(6, 8, 8, 16)
    build[:, :, :4, 0] += 1.0
    build[:, :, 4:, 1] += 1.0
    router = KMeansRouter.fit(build, dev, num_clusters=4, seed=0)
    fg_model = ForegroundMaskModel.fit(build, router, dev, dilate_patches=0, seed=0)
    gd = GlobalPCADetector.fit(build, dev, ev_threshold=0.95)
    raw = gd.score_4d(build, dev)
    rts = router.route_4d(build, dev)
    c_u = BoundedConditionalCalibrator.fit(raw.numpy(), rts.numpy(), num_routes=4, mode="upper95_unfloored")
    c_f = BoundedConditionalCalibrator.fit(raw.numpy(), rts.numpy(), num_routes=4, mode="upper95_floored", floor_alpha=0.5)
    c_s = BoundedConditionalCalibrator.fit(raw.numpy(), rts.numpy(), num_routes=4, mode="upper95_shift")
    fg_m = fg_model.predict_native_masks(build[:1], router, dev)
    tr = trace_worst_good_native_patches(
        sample_idx=0, raw_map_fine=raw[0].numpy(), route_map_fine=rts[0].numpy(),
        fg_mask_fine=fg_m[0], fg_model=fg_model, cal_unfloored=c_u, cal_floored=c_f, cal_shift=c_s,
    )
    assert len(tr) >= 2

    cs = StratifiedCoresetKNNDetector.fit(build, router, dev, coreset_size=32, pool_ksize=3, spatial_weight_in_select=0.5, seed=0)
    d0 = cs.score_4d(build[:1], dev, k_neighbors=(1,), spatial_lambda=0.0)[1]
    d1 = cs.score_4d(build[:1], dev, k_neighbors=(1,), spatial_lambda=0.5)[1]
    assert d0.shape == (1, 8, 8) and d1.shape == (1, 8, 8)
    assert torch.isfinite(d1).all()
