"""Comprehensive unit tests for `sc203_cal_lab` (parity, identity, weighted quantiles, budget cap, R4, smoke)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from sc203_cal_lab.calibrator import (
    CalibratorConfig,
    CompactINT8Router,
    apply_scale_calibrator,
    deterministic_coord_indices,
    fit_scale_calibrator,
    weighted_quantiles_1d,
)
from sc203_cal_lab.codec_and_bank import (
    CodecConfig,
    build_calibrated_bank,
    build_pure_bplus_bank,
    fit_pca_spectrum,
    load_sc3c_bank,
    score_sc3c_bank,
)
from sc203_cal_lab.datasets import (
    make_nested_subsets,
    make_resplit_indices,
    split_cal_fit_and_threshold,
)
from sc203_cal_lab.metrics import (
    ExtendedLocalization,
    evaluate_conformal_deployment_threshold,
    evaluate_predictions,
    paired_stratified_image_bootstrap,
)
from sc203_cal_lab.runners import evaluate_promotion_gate, primary_cal_config


def _make_synthetic_multiscale_tokens(
    *,
    n_build: int = 16,
    n_cal: int = 12,
    n_test: int = 10,
    dim: int = 64,
    seed: int = 42,
):
    """Generate two-regime normal tokens (low-var background + higher-var foreground) + defective test tokens."""
    rng = np.random.default_rng(seed)
    # 8x8 and 16x16 grids
    grids = (8, 16)
    out = {"build": [], "calibration": [], "test": []}

    # Shared low-rank normal subspaces per scale
    u_low = rng.normal(size=(dim, 12)).astype(np.float32)
    u_low, _ = np.linalg.qr(u_low)
    u_hi = rng.normal(size=(dim, 12)).astype(np.float32)
    u_hi, _ = np.linalg.qr(u_hi)
    fg_shift = rng.normal(loc=0.0, scale=2.5, size=(1, 1, dim)).astype(np.float32)

    labels = np.array([0] * (n_test // 2) + [1] * (n_test - n_test // 2), dtype=np.int64)
    masks = np.zeros((n_test, 224, 224), dtype=bool)
    for idx in range(n_test):
        if labels[idx] == 1:
            masks[idx, 90:130, 90:130] = True

    for g in grids:
        p = g * g
        yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
        is_fg = ((yy >= g // 4) & (yy < 3 * g // 4) & (xx >= g // 4) & (xx < 3 * g // 4)).ravel()

        def _gen(n_imgs: int, inject_defects: bool = False) -> np.ndarray:
            arr = np.zeros((n_imgs, p, dim), dtype=np.float32)
            for i in range(n_imgs):
                z_bg = rng.normal(size=(p, 12)).astype(np.float32) @ u_low.T + rng.normal(scale=0.05, size=(p, dim)).astype(np.float32)
                z_fg = rng.normal(size=(p, 12)).astype(np.float32) @ u_hi.T + rng.normal(scale=0.30, size=(p, dim)).astype(np.float32) + fg_shift[0]
                arr[i] = np.where(is_fg[:, None], z_fg, z_bg)
                if inject_defects and labels[i] == 1:
                    # Inject strong orthogonal anomaly in center patch block
                    center = ((yy >= (g * 90) // 224) & (yy < (g * 130) // 224) & (xx >= (g * 90) // 224) & (xx < (g * 130) // 224)).ravel()
                    arr[i, center] += rng.normal(scale=2.0, size=(int(center.sum()), dim)).astype(np.float32)
            return arr.astype(np.float16)

        out["build"].append(_gen(n_build))
        out["calibration"].append(_gen(n_cal))
        out["test"].append(_gen(n_test, inject_defects=True))

    return out, labels, masks


def test_parity_with_sc203_bplus_int8_and_dct_int4():
    """Verify exact numerical parity against `sc203_bplus/subspace_codec.py` for INT8 and 2D-DCT-INT4."""
    ref_mod = pytest.importorskip("sc203_bplus.subspace_codec")
    device = torch.device("cpu")
    toks, _, _ = _make_synthetic_multiscale_tokens(n_build=12, n_cal=6, n_test=4, dim=64, seed=7)
    b_t = [torch.as_tensor(x, dtype=torch.float32) for x in toks["build"]]
    t_t = [torch.as_tensor(x, dtype=torch.float32) for x in toks["test"]]

    ref_spectra = [ref_mod.fit_pca_spectrum(x, device=device, ev_threshold=0.99) for x in b_t]
    cal_spectra = [fit_pca_spectrum(x, device=device, ev_threshold=0.99) for x in toks["build"]]

    for codec in ("int8", "int4_dct"):
        ref_cfg = ref_mod.SubspaceCodecConfig(side_mode="adaptive", codec=codec, use_qr=True, budget_bytes=None)
        ref_enc = ref_mod.encode_class_bank(ref_spectra, ref_cfg)
        ref_ld = ref_mod.load_class_bank(ref_enc["payload"], device, compute_diagnostics=False)
        ref_scores, ref_maps = ref_mod.score_multiscale_bank(t_t, ref_ld, device)

        new_cfg = CodecConfig(side_mode="adaptive", codec=codec, use_qr=True, budget_bytes=None)
        new_enc = build_pure_bplus_bank(cal_spectra, new_cfg)
        new_ld = load_sc3c_bank(new_enc["payload"], device)
        new_scores, new_maps = score_sc3c_bank(toks["test"], new_ld, device)

        assert torch.allclose(ref_scores, new_scores, atol=1e-5, rtol=1e-5)
        assert torch.allclose(ref_maps, new_maps, atol=1e-5, rtol=1e-5)


def test_deterministic_coord_indices_fixed_vector_and_deployed_routing():
    """Verify frozen SplitMix64 coordinate generator test vector and identical quantized routing."""
    idx_a = deterministic_coord_indices(768, 64, coord_seed=20301)
    idx_b = deterministic_coord_indices(768, 64, coord_seed=20301)
    assert np.array_equal(idx_a, idx_b)
    assert len(idx_a) == 64
    assert len(np.unique(idx_a)) == 64
    assert np.all(np.diff(idx_a) > 0)
    # Lock exact first 8 & last 4 indices as frozen regression test vector
    expected_head = np.array([14, 19, 48, 74, 79, 82, 90, 96], dtype=np.int64)
    expected_tail = np.array([728, 740, 741, 746], dtype=np.int64)
    assert np.array_equal(idx_a[:8], expected_head)
    assert np.array_equal(idx_a[-4:], expected_tail)
    # Verify seed separation actually changes coordinate subset
    idx_diff = deterministic_coord_indices(768, 64, coord_seed=20302)
    assert not np.array_equal(idx_a, idx_diff)

    # Verify router uses deployed quantized centers consistently
    device = torch.device("cpu")
    toks, _, _ = _make_synthetic_multiscale_tokens(n_build=8, n_cal=6, n_test=4, dim=96, seed=11)
    rtr = CompactINT8Router.fit(toks["build"][0], device, router_type="coords64_int8", num_routes=8, coord_seed=20301, router_seed=0)
    r1 = rtr.route_tokens_3d(toks["calibration"][0], device)
    r2 = rtr.route_tokens_3d(toks["calibration"][0], device)
    assert torch.equal(r1, r2)
    assert rtr.payload_bytes() == 8 * (64 + 2)


def test_image_balanced_weighted_quantiles_imbalance_and_ties():
    """Codex 500-vs-10x10 test: large image gets 1/11 weight instead of 5/6, plus exact right-continuous ties."""
    # 1 image with 500 tokens of value 10.0, and 10 images with 10 tokens each of value 1.0
    n_imgs = 11
    h_p, w_p = 25, 20  # 500 patches per image
    scores = np.zeros((n_imgs, h_p, w_p), dtype=np.float64)
    routes = np.ones((n_imgs, h_p, w_p), dtype=np.int64)  # default route 1

    # Route 0: image 0 has all 500 patches=10.0; images 1..10 have 10 patches=1.0
    routes[0, :, :] = 0
    scores[0, :, :] = 10.0
    for i in range(1, 11):
        routes[i, 0, :10] = 0
        scores[i, 0, :10] = 1.0
        scores[i, 1:, :] = 2.0

    # Under image_balanced: route 0 has 10/11 mass at 1.0 and 1/11 mass at 10.0 -> q50 = 1.0, q95 = 10.0!
    p_bal = fit_scale_calibrator(scores, routes, num_routes=2, config=primary_cal_config(quantile_mode="image_balanced"))
    assert p_bal.route_b_raw[0] == pytest.approx(1.0)
    assert p_bal.route_d_raw[0] == pytest.approx(9.0)

    # Under token_pooled: route 0 has 500/600 mass at 10.0 -> q50 = 10.0!
    p_pool = fit_scale_calibrator(scores, routes, num_routes=2, config=primary_cal_config(quantile_mode="token_pooled"))
    assert p_pool.route_b_raw[0] == pytest.approx(10.0)

    # Exact tie test on weighted_quantiles_1d
    vals = np.array([1.0, 1.0, 2.0, 2.0, 5.0])
    ws = np.array([0.2, 0.3, 0.1, 0.2, 0.2])  # CDF: 1.0->0.5, 2.0->0.8, 5.0->1.0
    q = weighted_quantiles_1d(vals, ws, [0.50, 0.5001, 0.80, 0.95])
    assert np.allclose(q, [1.0, 2.0, 2.0, 5.0])


def test_identity_fallback_and_a1_a2_unsupported_route_rules():
    """Verify K=1 algebraic identity, eta=0 bit-exact bypass, n_k<3 fallback, degenerate spread, and A1/A2 rules."""
    device = torch.device("cpu")
    toks, _, _ = _make_synthetic_multiscale_tokens(n_build=10, n_cal=8, n_test=4, dim=64, seed=19)
    spectra = [fit_pca_spectrum(t, device=device) for t in toks["build"]]
    ccfg = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None)

    # 1. K=1 algebraic identity (NO shortcut!)
    rtrs_k1 = [CompactINT8Router.fit(t, device, router_type="coords64_int8", num_routes=1) for t in toks["build"]]
    bank_k1 = build_calibrated_bank(spectra, rtrs_k1, toks["calibration"], ccfg, primary_cal_config(), device)
    ld_pca = load_sc3c_bank(bank_k1["pca_only_payload"], device)
    ld_k1 = load_sc3c_bank(bank_k1["payload"], device)
    s_raw, m_raw = score_sc3c_bank(toks["test"], ld_pca, device)
    s_k1, m_k1 = score_sc3c_bank(toks["test"], ld_k1, device)
    assert float((m_raw - m_k1).abs().max().item()) < 1e-5
    assert float((s_raw - s_k1).abs().max().item()) < 1e-5

    # 2. eta=0 production bypass is strictly bit-exact (0.0 diff) on same PCA payload
    rtrs_k8 = [CompactINT8Router.fit(t, device, router_type="coords64_int8", num_routes=8) for t in toks["build"]]
    bank_e0 = build_calibrated_bank(spectra, rtrs_k8, toks["calibration"], ccfg, primary_cal_config(blend_eta=0.0), device)
    ld_pca8 = load_sc3c_bank(bank_e0["pca_only_payload"], device)
    ld_e0 = load_sc3c_bank(bank_e0["payload"], device)
    _, m_raw8 = score_sc3c_bank(toks["test"], ld_pca8, device)
    _, m_e0 = score_sc3c_bank(toks["test"], ld_e0, device)
    assert torch.equal(m_raw8, m_e0)

    # 3. Unsupported route (n_k < 3) returns identity for A5, pooled z-score for A1/A2
    rng = np.random.default_rng(0)
    sc = rng.uniform(1.0, 5.0, size=(6, 4, 4))
    rt = np.zeros((6, 4, 4), dtype=np.int64)
    rt[0, 0, 0] = 1  # route 1 only in 1 image (< 3 -> unsupported)

    p_a5 = fit_scale_calibrator(sc, rt, num_routes=2, config=primary_cal_config(cal_mode="A5_primary"))
    assert p_a5.supported[0] == 1 and p_a5.supported[1] == 0
    assert p_a5.slope_a[1] == 1.0 and p_a5.intercept_b[1] == 0.0

    p_a2 = fit_scale_calibrator(sc, rt, num_routes=2, config=primary_cal_config(cal_mode="A2_floored_z"))
    assert p_a2.supported[1] == 0
    assert p_a2.slope_a[1] == pytest.approx(1.0 / p_a2.pooled_d, rel=1e-5)
    assert p_a2.intercept_b[1] == pytest.approx(-p_a2.pooled_b / p_a2.pooled_d, rel=1e-5)

    # 4. Degenerate constant scores (d_* == 0) fall back cleanly to identity
    sc_const = np.full((6, 4, 4), 3.14, dtype=np.float64)
    p_deg = fit_scale_calibrator(sc_const, rt, num_routes=2, config=primary_cal_config())
    assert p_deg.degenerate_pooled is True
    assert np.all(p_deg.slope_a == 1.0) and np.all(p_deg.intercept_b == 0.0)


def test_strict_hard_byte_caps_across_codecs_and_routers():
    """Verify SC3C serialization strictly respects hard byte caps for INT8 & DCT-INT4 with all router types."""
    device = torch.device("cpu")
    toks, _, _ = _make_synthetic_multiscale_tokens(n_build=12, n_cal=8, n_test=4, dim=128, seed=23)
    spectra = [fit_pca_spectrum(t, device=device) for t in toks["build"]]

    for codec in ("int8", "int4_dct"):
        for rtype in ("coords64_int8", "dct32_int8"):
            rtrs = [CompactINT8Router.fit(t, device, router_type=rtype, num_routes=16) for t in toks["build"]]
            for cap_kib in (8, 12, 16):
                cap_b = cap_kib * 1024
                ccfg = CodecConfig(side_mode="adaptive", codec=codec, budget_bytes=cap_b)
                bank = build_calibrated_bank(spectra, rtrs, toks["calibration"], ccfg, primary_cal_config(), device)
                assert bank["feasible"] is True
                assert bank["raw_bytes"] <= cap_b
                ld = load_sc3c_bank(bank["payload"], device)
                s_t, m_t = score_sc3c_bank(toks["test"], ld, device)
                assert torch.isfinite(s_t).all() and torch.isfinite(m_t).all()


def test_r4_conformal_threshold_disjoint_split_and_feasibility():
    """Verify R4 independent split is disjoint and order-statistic threshold flags infeasible sample counts."""
    fit_idx, thr_idx = split_cal_fit_and_threshold(50, fit_fraction=0.60, seed=100)
    assert len(fit_idx) == 30 and len(thr_idx) == 20
    assert set(fit_idx.tolist()).isdisjoint(set(thr_idx.tolist()))

    # 18 threshold images -> j = ceil(19 * 0.95) = 19 > 18 -> infeasible at 5%, feasible at 10% (j=18 <= 18)
    cal18 = np.linspace(0.0, 1.0, 18)
    y = np.array([0] * 10 + [1] * 10)
    ts = np.concatenate([np.linspace(0.1, 1.2, 10), np.linspace(0.8, 2.0, 10)])
    r5_infeas = evaluate_conformal_deployment_threshold(cal18, y, ts, nominal_far=0.05)
    assert r5_infeas["feasible"] == 0 and r5_infeas["threshold"] is None
    r10_feas = evaluate_conformal_deployment_threshold(cal18, y, ts, nominal_far=0.10)
    assert r10_feas["feasible"] == 1 and r10_feas["order_j"] == 18

    # 19 threshold images -> j = ceil(20 * 0.95) = 19 <= 19 -> feasible at 5%
    cal19 = np.linspace(0.0, 1.0, 19)
    r5_feas = evaluate_conformal_deployment_threshold(cal19, y, ts, nominal_far=0.05)
    assert r5_feas["feasible"] == 1 and r5_feas["order_j"] == 19
    assert r5_feas["threshold"] == pytest.approx(1.0)


def test_nested_subsets_resplit_bootstrap_and_promotion_gate_smoke():
    """End-to-end smoke test covering A0->A5, shift_only, nested R2 subsets, R1 resplit, bootstrap, and gate."""
    device = torch.device("cpu")
    toks, labels, masks = _make_synthetic_multiscale_tokens(n_build=16, n_cal=12, n_test=10, dim=64, seed=99)

    # Check nested subsets & resplit invariants
    nested = make_nested_subsets(12, (4, 8, 12, 16), seed=0)
    assert list(nested.keys()) == [4, 8, 12]
    assert set(nested[4].tolist()).issubset(set(nested[8].tolist()))
    b_idx, c_idx = make_resplit_indices(16, 12, split_seed=5)
    assert len(b_idx) == 16 and len(c_idx) == 12
    assert set(b_idx.tolist()).isdisjoint(set(c_idx.tolist()))

    spectra = [fit_pca_spectrum(t, device=device) for t in toks["build"]]
    rtrs = [CompactINT8Router.fit(t, device, router_type="coords64_int8", num_routes=8) for t in toks["build"]]
    ccfg = CodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024)
    ev = ExtendedLocalization(masks).on_device(device)

    b_bank = build_pure_bplus_bank(spectra, ccfg)
    b_ld = load_sc3c_bank(b_bank["payload"], device)
    s_b, m_b = score_sc3c_bank(toks["test"], b_ld, device)
    met_b = evaluate_predictions(labels, masks, s_b, m_b, device, evaluator=ev)
    assert met_b["all_finite"] == 1

    # Verify all ladder modes + shift_only run cleanly with finite outputs
    for mode in ("A0_raw", "A1_unfloored_z", "A2_floored_z", "A3_reanchored_noshrink", "A4_reanchored_shrink_eta1", "A5_primary", "shift_only"):
        cb = build_calibrated_bank(spectra, rtrs, toks["calibration"], ccfg, primary_cal_config(cal_mode=mode), device)
        cld = load_sc3c_bank(cb["payload"], device)
        sc, mc, diag = score_sc3c_bank(toks["test"], cld, device, return_diagnostics=True)
        met = evaluate_predictions(labels, masks, sc, mc, device, evaluator=ev)
        assert met["all_finite"] == 1
        assert 0.0 <= diag["test_fallback_token_frac_mean"] <= 1.0
        if mode == "A5_primary":
            s_a5, m_a5, bank_a5 = sc, mc, cb

    # Verify paired stratified bootstrap & promotion gate across 2 synthetic datasets
    boot_items = [
        {
            "dataset": "mvtec_ad",
            "category": "carpet",
            "labels": labels,
            "masks": masks,
            "scores_a": s_a5.numpy(),
            "scores_b": s_b.numpy(),
            "maps_a": m_a5.numpy(),
            "maps_b": m_b.numpy(),
        },
        {
            "dataset": "visa",
            "category": "pcb2",
            "labels": labels,
            "masks": masks,
            "scores_a": s_a5.numpy(),
            "scores_b": s_b.numpy(),
            "maps_a": m_a5.numpy(),
            "maps_b": m_b.numpy(),
        },
    ]
    boot = paired_stratified_image_bootstrap(boot_items, n_resamples=60, seed=0)
    assert boot["equal_dataset_macro"]["pixel_ap"] is not None
    dev_rows = [
        {"variant": "3_cal_A5_256", "raw_bytes": bank_a5["raw_bytes"], "all_finite": 1},
    ]
    verdict = evaluate_promotion_gate(dev_rows, boot)
    assert verdict["overall_verdict"] in ("PROMOTE_TO_BLIND", "HOLD_OR_INCONCLUSIVE", "FAIL")
    assert verdict["criteria"]["systems_budget_and_finite_pass"] is True


def test_cal_lab_mvtec_center_crop_masks_and_valid_loc_consistency(tmp_path: Path):
    """Verify sc203_cal_lab aligns MVTec AD center-crop masks, filters empty defect masks, and rejects stale MVTec R5 caches."""
    from PIL import Image
    from sc203_cal_lab.datasets import (
        _resize_mask_with_fallback,
        expected_mask_geometry,
        load_locked_manifest_split,
        validate_npz_mask_geometry,
    )
    from sc203_cal_lab.runners import run_tier3_r5_offline_bootstrap

    h_orig, w_orig = 512, 512
    mask_inner = np.zeros((h_orig, w_orig), dtype=np.uint8)
    mask_inner[160:240, 200:280] = 255
    inner_p = tmp_path / "inner.png"
    Image.fromarray(mask_inner, mode="L").save(inner_p)

    mask_border = np.zeros((h_orig, w_orig), dtype=np.uint8)
    mask_border[4:16, 4:16] = 255
    border_p = tmp_path / "border.png"
    Image.fromarray(mask_border, mode="L").save(border_p)

    good_p = tmp_path / "good.png"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(good_p)

    # Border defect becomes empty under mvtec_ad center-crop, remains non-empty under visa full-frame
    m_b_cc, _, clip_cc = _resize_mask_with_fallback(border_p, (224, 224), preprocessing="center-crop")
    m_b_ff, _, clip_ff = _resize_mask_with_fallback(border_p, (224, 224), preprocessing="full-frame")
    assert clip_cc is True and not m_b_cc.any()
    assert clip_ff is False and m_b_ff.any()

    man = {
        "dataset": "mvtec_ad",
        "category": "bottle",
        "records": [
            {"image_id": "b0", "path": "good.png", "split": "build"},
            {"image_id": "c0", "path": "good.png", "split": "calibration"},
            {"image_id": "t0", "path": "good.png", "split": "test", "label": 0, "mask": None},
            {"image_id": "t1", "path": "good.png", "split": "test", "label": 1, "mask": "inner.png"},
            {"image_id": "t2", "path": "good.png", "split": "test", "label": 1, "mask": "border.png"},
        ],
    }
    mp = tmp_path / "mvtec_bottle.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    sp = load_locked_manifest_split(mp, tmp_path, mask_size=(224, 224))
    assert sp["preprocessing"] == "center-crop"
    assert sp["mask_geometry"] == "center-crop-v1"
    assert sp["valid_loc"].tolist() == [True, True, False]
    assert sp["mask_crop_audit"]["n_emptied_by_crop"] == 1

    # Verify evaluate_predictions and paired_stratified_image_bootstrap exclude index 5 (label=1, empty mask) from localization
    device = torch.device("cpu")
    rng = np.random.default_rng(55)
    labels = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    masks = np.zeros((6, 32, 32), dtype=bool)
    masks[2, 8:14, 8:14] = True
    masks[3, 10:16, 10:16] = True
    masks[4, 12:18, 12:18] = True
    valid_loc = np.array([True, True, True, True, True, False], dtype=bool)

    maps_a = rng.normal(0.0, 0.5, size=(6, 32, 32)).astype(np.float32)
    maps_b = maps_a.copy()
    maps_a[masks] += 3.0
    maps_b[masks] += 1.5
    scores_a = np.array([0.1, 0.2, 2.0, 2.5, 3.0, 2.2], dtype=np.float32)
    scores_b = np.array([0.1, 0.2, 1.5, 1.8, 2.0, 1.6], dtype=np.float32)

    maps_a_corrupt = maps_a.copy()
    maps_a_corrupt[5] = 999.0

    ev_v = ExtendedLocalization(masks[valid_loc]).on_device(device)
    m_clean = evaluate_predictions(labels, masks, scores_a, maps_a, device, evaluator=ev_v)
    m_corrupt = evaluate_predictions(labels, masks, scores_a, maps_a_corrupt, device, evaluator=ev_v)
    assert m_clean["n_valid_loc_images"] == 5
    assert abs(m_clean["aupro_05"] - m_corrupt["aupro_05"]) < 1e-12
    assert abs(m_clean["pixel_ap"] - m_corrupt["pixel_ap"]) < 1e-12

    b_clean = paired_stratified_image_bootstrap(
        [{"dataset": "mvtec_ad", "category": "c", "labels": labels, "masks": masks, "scores_a": scores_a, "scores_b": scores_b, "maps_a": maps_a, "maps_b": maps_b}],
        n_resamples=200,
        seed=9,
    )
    b_corrupt = paired_stratified_image_bootstrap(
        [{"dataset": "mvtec_ad", "category": "c", "labels": labels, "masks": masks, "scores_a": scores_a, "scores_b": scores_b, "maps_a": maps_a_corrupt, "maps_b": maps_b}],
        n_resamples=200,
        seed=9,
    )
    for mkey in ("pixel_ap", "aupro_05", "image_auroc"):
        assert abs(b_clean["equal_dataset_macro"][mkey]["delta_mean_pp"] - b_corrupt["equal_dataset_macro"][mkey]["delta_mean_pp"]) < 1e-12

    # Verify R5 offline bootstrap rejects stale MVTec checkpoints AND untagged MVTec npz, while accepting legacy VisA
    r5_dir = tmp_path / "r5_test"
    maps_dir = r5_dir / "tier2_saved_maps"
    maps_dir.mkdir(parents=True)
    dummy_row = [{"variant": "3_cal_A5_256", "raw_bytes": 200000, "all_finite": 1}]
    # Legacy VisA npz (no mask_geometry) + legacy VisA checkpoint (no mask_preprocessing) -> valid
    np.savez(maps_dir / "visa__pcb2.npz", labels=labels, masks=masks, scores_cal_256=scores_a, scores_bplus_256=scores_b, maps_cal_256=maps_a, maps_bplus_256=maps_b)
    with np.load(maps_dir / "visa__pcb2.npz", allow_pickle=False) as z_v:
        validate_npz_mask_geometry(z_v, "visa", maps_dir / "visa__pcb2.npz")

    # Stale MVTec checkpoint (missing mask_preprocessing) -> rejected by R5
    (r5_dir / "tier2_dev27_checkpoint.json").write_text(
        json.dumps({"mvtec_ad/bottle": {"rows": dummy_row}, "visa/pcb2": {"rows": dummy_row}}),
        encoding="utf-8",
    )
    np.savez(maps_dir / "mvtec_ad__bottle.npz", labels=labels, masks=masks, scores_cal_256=scores_a, scores_bplus_256=scores_b, maps_cal_256=maps_a, maps_bplus_256=maps_b)
    with pytest.raises(ValueError, match="Stale Tier 2 checkpoint entry"):
        run_tier3_r5_offline_bootstrap(out_dir=r5_dir, items=(("mvtec_ad", "bottle"), ("visa", "pcb2")), n_resamples=20)

    # Fresh MVTec checkpoint but stale untagged MVTec npz -> rejected by R5
    (r5_dir / "tier2_dev27_checkpoint.json").write_text(
        json.dumps({"mvtec_ad/bottle": {"mask_preprocessing": "center-crop", "rows": dummy_row}, "visa/pcb2": {"rows": dummy_row}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Stale or untagged MVTec AD cache"):
        run_tier3_r5_offline_bootstrap(out_dir=r5_dir, items=(("mvtec_ad", "bottle"), ("visa", "pcb2")), n_resamples=20)

    # Fresh MVTec npz with mask_geometry -> R5 succeeds cleanly (even alongside legacy VisA)
    np.savez(
        maps_dir / "mvtec_ad__bottle.npz",
        labels=labels,
        masks=masks,
        valid_loc=valid_loc,
        mask_geometry=np.asarray(expected_mask_geometry("mvtec_ad")),
        scores_cal_256=scores_a,
        scores_bplus_256=scores_b,
        maps_cal_256=maps_a,
        maps_bplus_256=maps_b,
    )
    verdict = run_tier3_r5_offline_bootstrap(out_dir=r5_dir, items=(("mvtec_ad", "bottle"), ("visa", "pcb2")), n_resamples=40)
    assert verdict["overall_verdict"] in ("PROMOTE_TO_BLIND", "HOLD_OR_INCONCLUSIVE", "FAIL")


def test_cal_lab_mask_loader_matches_sc203_bplus_if_installed(tmp_path: Path):
    """Cross-package exact parity check (isolated so standalone cal_lab bundle never skips other assertions)."""
    from PIL import Image
    from sc203_cal_lab.datasets import _resize_mask_with_fallback

    bplus_ds = pytest.importorskip("sc203_bplus.datasets_extra")
    mask_inner = np.zeros((512, 512), dtype=np.uint8)
    mask_inner[160:240, 200:280] = 255
    inner_p = tmp_path / "inner.png"
    Image.fromarray(mask_inner, mode="L").save(inner_p)

    for pp in ("center-crop", "full-frame"):
        m_cal, f_cal, c_cal = _resize_mask_with_fallback(inner_p, (224, 224), preprocessing=pp)
        m_bp, f_bp, c_bp = bplus_ds._resize_mask_with_fallback(inner_p, (224, 224), preprocessing=pp)
        assert np.array_equal(m_cal, m_bp)
        assert abs(f_cal - f_bp) < 1e-12
        assert c_cal == c_bp
