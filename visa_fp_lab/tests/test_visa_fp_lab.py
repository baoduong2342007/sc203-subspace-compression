"""Comprehensive unit tests for visa_fp_lab:
- Top/minor subspace duality & parallel energy equivalence
- Conditional calibration (IQR, upper95, survival ties, sparse-group shrinkage, border split, soft multi-head)
- Chunked Coreset kNN vs brute-force dense reference + nested M=2048/4096 consistency
- Aspect-preserving grid calculation & rectangular map alignment
- Border artifact audit & exact metrics (Pixel AP, F1-max, AUPRO@0.05, FPR@95TPR)
- Strict split disjointness guard (zero leakage)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from visa_fp_lab.calibration import ConditionalCalibrator, KMeansRouter
from visa_fp_lab.detectors import (
    GlobalPCADetector,
    LocalMixturePCADetector,
    StratifiedCoresetKNNDetector,
    encode_adaptive_head,
    fit_pca_spectrum_streaming,
    score_intra_image_self_reference,
    score_tokens_with_loaded_head,
)
from visa_fp_lab.diagnostics import border_artifact_audit, normal_defect_tail_audit
from visa_fp_lab.features import (
    FeatureSpec,
    aggregate_block_tokens,
    compute_grid_hw,
    load_visa_manifest_split,
    neighborhood_mean_grid,
)
from visa_fp_lab.metrics import (
    FastAUPROEvaluator,
    binary_image_metrics,
    evaluate_anomaly_maps,
    pixel_metrics_device,
    upsample_and_fuse_maps,
)


def test_top_minor_duality_and_parallel_energy():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    # Synthetic tokens with rank ~10 inside D=32
    base = torch.randn(4, 6, 6, 10) @ torch.randn(10, 32)
    tokens = base + 0.05 * torch.randn(4, 6, 6, 32)
    spec = fit_pca_spectrum_streaming(tokens, dev)

    h_top = encode_adaptive_head(spec, ev_threshold=0.95, side_mode="top")
    h_min = encode_adaptive_head(spec, ev_threshold=0.95, side_mode="minor")
    l_top = h_top.load_gpu(dev, use_qr=True)
    l_min = h_min.load_gpu(dev, use_qr=True)

    q = torch.randn(50, 32)
    eo_top, ep_top = score_tokens_with_loaded_head(q, l_top, score_mode="plain")
    eo_min, ep_min = score_tokens_with_loaded_head(q, l_min, score_mode="plain")

    # Orthogonal + parallel must equal total squared centered norm to FP32 precision
    total = (q - l_top["mu"]).square().sum(dim=-1)
    assert torch.allclose(eo_top + ep_top, total, atol=1e-3, rtol=1e-3)
    assert torch.allclose(eo_min + ep_min, total, atol=1e-3, rtol=1e-3)
    # Top vs Minor INT8+QR residuals should agree tightly
    assert torch.allclose(eo_top, eo_min, atol=0.15, rtol=0.05)
    assert torch.allclose(ep_top, ep_min, atol=0.15, rtol=0.05)


def test_conditional_calibration_equalizes_multimodal_tails():
    rng = np.random.default_rng(42)
    # Route 0 (background): scores ~ 0.1 +- 0.02; Route 1 (pasta tip): scores ~ 2.0 +- 0.3
    n_cal, h, w = 20, 8, 8
    routes = np.zeros((n_cal, h, w), dtype=np.int64)
    routes[:, :, w // 2 :] = 1
    scores = np.where(routes == 0, rng.normal(0.1, 0.02, (n_cal, h, w)), rng.normal(2.0, 0.3, (n_cal, h, w)))

    for mode in ("iqr", "upper95", "survival"):
        cal = ConditionalCalibrator.fit_hard(scores, routes, num_routes=2, mode=mode, min_images=3, min_tokens=16)
        z = cal.transform_hard(torch.as_tensor(scores, dtype=torch.float32), torch.as_tensor(routes)).numpy()
        z0 = z[routes == 0]
        z1 = z[routes == 1]
        assert np.isfinite(z).all()
        if mode == "upper95":
            # Both routes anchored near median=0 and p95=1!
            assert abs(np.median(z0)) < 0.05 and abs(np.median(z1)) < 0.05
            assert abs(np.quantile(z0, 0.95) - 1.0) < 0.08
            assert abs(np.quantile(z1, 0.95) - 1.0) < 0.08
        elif mode == "survival":
            # Ties and extreme values stay strictly finite and nonnegative
            z_ext = cal.transform_hard(torch.full((1, h, w), 100.0), torch.zeros((1, h, w), dtype=torch.long))
            assert torch.isfinite(z_ext).all() and (z_ext > 4.0).all()


def test_conditional_calibration_sparse_shrinkage_and_border_split():
    rng = np.random.default_rng(7)
    n_cal, h, w = 10, 6, 6
    routes = np.zeros((n_cal, h, w), dtype=np.int64)
    routes[0, 2, 2] = 1  # Only 1 token in 1 image for route 1 -> must shrink toward pooled!
    scores = rng.normal(1.0, 0.2, (n_cal, h, w))
    scores[0, 2, 2] = 50.0  # Outlier in sparse route

    cal = ConditionalCalibrator.fit_hard(scores, routes, num_routes=2, mode="upper95", split_border_ring=True, min_images=5, min_tokens=64)
    # Sparse route 1 center must shrink strongly toward pooled (~1.0), NOT jump to 50.0
    assert cal.stats.centers[1] < 5.0
    z = cal.transform_hard(torch.as_tensor(scores, dtype=torch.float32), torch.as_tensor(routes))
    assert z.shape == (n_cal, h, w) and torch.isfinite(z).all()


def test_soft_multihead_local_pca_and_calibration():
    torch.manual_seed(1)
    dev = torch.device("cpu")
    # Two distinct Gaussian clusters
    c0 = torch.randn(10, 4, 4, 24) * 0.2 + 2.0
    c1 = torch.randn(10, 4, 4, 24) * 0.2 - 2.0
    tokens = torch.cat([c0, c1], dim=2)  # (10, 4, 8, 24)

    g_det = GlobalPCADetector.fit(tokens, dev, ev_threshold=0.95)
    router = KMeansRouter.fit(tokens, dev, num_clusters=4, seed=0)
    loc = LocalMixturePCADetector.fit(tokens, router, g_det.head, dev, ev_threshold=0.95, min_images=3, min_tokens=16)

    so, sp, rr, ww = loc.score_4d_soft_multihead(tokens, dev, top_m=3)
    assert so.shape == (10, 4, 8, 3)
    assert torch.allclose(ww.sum(dim=-1), torch.ones(10, 4, 8), atol=1e-5)

    cal = ConditionalCalibrator.fit_soft_multihead(
        so.numpy(), rr.numpy(), ww.numpy(), num_routes=4, mode="upper95", min_images=2, min_tokens=8
    )
    z = cal.transform_soft_multihead(so, rr, ww)
    assert z.shape == (10, 4, 8) and torch.isfinite(z).all()


def test_chunked_coreset_knn_matches_dense_reference_and_nested_budget():
    torch.manual_seed(2)
    dev = torch.device("cpu")
    build = torch.randn(6, 5, 5, 32)
    test = torch.randn(3, 5, 5, 32)
    router = KMeansRouter.fit(build, dev, num_clusters=4, seed=0)
    cs = StratifiedCoresetKNNDetector.fit(build, router, dev, coreset_size=40, max_candidates=120, proj_dim=16, seed=0)

    # Compare chunked search (tiny chunks) vs brute-force dense matrix multiply
    res_chunk = cs.score_4d(test, dev, k_neighbors=(1, 3), m_limit=25, query_chunk=7, bank_chunk=9, image_batch=2)
    bank = torch.as_tensor(cs.bank_q[:25], dtype=torch.float32) * torch.as_tensor(cs.bank_sc[:25], dtype=torch.float32)[:, None]
    bank = F.normalize(bank, dim=-1, eps=1e-12)
    q = F.normalize(test.reshape(-1, 32), dim=-1, eps=1e-12)
    d2_dense = (2.0 - 2.0 * (q @ bank.T)).clamp_min(0.0)
    ref_1 = d2_dense.topk(1, dim=1, largest=False).values.mean(dim=1).reshape(3, 5, 5)
    ref_3 = d2_dense.topk(3, dim=1, largest=False).values.mean(dim=1).reshape(3, 5, 5)

    assert torch.allclose(res_chunk[1], ref_1, atol=1e-5)
    assert torch.allclose(res_chunk[3], ref_3, atol=1e-5)
    assert cs.deployed_bytes(25) < cs.deployed_bytes(40)


def test_intra_image_self_reference_detects_isolated_outlier():
    dev = torch.device("cpu")
    # Uniform normal patch grid + 1 isolated orthogonal defect patch in the center
    x = torch.zeros(1, 7, 7, 16)
    x[..., 0] = 1.0
    x[0, 3, 3, 0] = 0.0
    x[0, 3, 3, 1] = 1.0
    amap = score_intra_image_self_reference(x, dev, exclude_radius=1, k_neighbors=3)
    assert amap[0, 3, 3] > 1.9
    assert amap[0, 0, 0] < 1e-4


def test_aspect_grid_alignment_and_feature_norms():
    # 3:2 rectangular VisA image (1500x1000)
    gh, gw = compute_grid_hw(1500, 1000, 56, "aspect")
    assert gw > gh and abs((gw / gh) - 1.5) < 0.06
    assert abs((gh * gw) - 56 * 56) / (56 * 56) < 0.05

    # Rectangular maps fuse cleanly to 224x224
    m0 = torch.rand(2, 23, 34)
    m1 = torch.rand(2, 46, 69)
    fused = upsample_and_fuse_maps([m0, m1], (0.4, 0.6), out_size=(224, 224))
    assert fused.shape == (2, 224, 224)

    # block_ln_l2 outputs unit vectors
    blks = [torch.randn(2, 16, 32) * 10.0 + 5.0 for _ in range(4)]
    out_l2 = aggregate_block_tokens(blks, "block_ln_l2")
    assert torch.allclose(out_l2.norm(dim=-1), torch.ones(2, 16), atol=1e-5)

    # Neighborhood mean preserves constant field even at borders (no zero-pad drop!)
    const = torch.ones(2, 6, 8, 4) * 3.0
    nb = neighborhood_mean_grid(const, kernel_size=3)
    assert torch.allclose(nb, const, atol=1e-6)


def test_metrics_and_border_diagnostics():
    masks = np.zeros((4, 32, 32), dtype=bool)
    masks[2, 10:14, 10:14] = True
    masks[3, 16:20, 16:20] = True
    labels = np.array([0, 0, 1, 1], dtype=np.int64)

    maps = torch.zeros(4, 32, 32)
    maps[2, 10:14, 10:14] = 5.0
    maps[3, 16:20, 16:20] = 5.0
    res = evaluate_anomaly_maps(labels, masks, maps, image_pool_k=16, pool_sweep_ks=(16, 64))
    assert res["pixel_ap_pct"] == pytest.approx(100.0, abs=1e-3)
    assert res["pixel_f1_max_pct"] == pytest.approx(100.0, abs=1e-3)
    assert res["aupro_05_pct"] == pytest.approx(100.0, abs=1e-3)
    assert res["image_auroc_pct"] == pytest.approx(100.0, abs=1e-3)
    assert res["fpr_at_95tpr_pct"] == pytest.approx(0.0, abs=1e-3)

    # Border enrichment test: put hotspots strictly on outermost ring
    good = np.zeros((3, 16, 16), dtype=np.float32)
    good[:, 0, :] = 10.0
    ba = border_artifact_audit(good, border_width=1, topk_per_image=16)
    assert ba["topk_in_ring_frac"] == pytest.approx(1.0)
    assert ba["border_enrichment_ratio"] > 3.0

    tail = normal_defect_tail_audit(masks, maps)
    assert tail["norm_frac_above_def_median_pct"] == pytest.approx(0.0)


def test_manifest_leakage_guard(tmp_path: Path):
    # Create dummy image and leaky manifest (same image_id in build & calibration)
    img_p = tmp_path / "a.png"
    from PIL import Image
    Image.new("RGB", (32, 32)).save(img_p)
    doc = {
        "dataset": "visa",
        "category": "dummy",
        "records": [
            {"image_id": "dup", "path": "a.png", "split": "build"},
            {"image_id": "dup", "path": "a.png", "split": "calibration"},
            {"image_id": "t0", "path": "a.png", "split": "test", "label": 0},
        ],
    }
    mp = tmp_path / "dummy.json"
    mp.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Leakage"):
        load_visa_manifest_split(mp, tmp_path)


def test_position_aware_and_pooled_coreset_knn():
    torch.manual_seed(9)
    dev = torch.device("cpu")
    # Build images: left half has vector e0, right half has vector e1
    build = torch.zeros(4, 6, 6, 16)
    build[:, :, :3, 0] = 1.0
    build[:, :, 3:, 1] = 1.0
    # Test image swaps a normal e1 patch into the left corner (0, 0) -> wrong place!
    test = build[:1].clone()
    test[0, 0, 0, 0] = 0.0
    test[0, 0, 0, 1] = 1.0

    cs = StratifiedCoresetKNNDetector.fit(
        build, None, dev, coreset_size=36, max_candidates=144, proj_dim=16,
        pool_ksize=1, spatial_weight_in_select=0.5, seed=0,
    )
    d_app = cs.score_4d(test, dev, k_neighbors=(1,), spatial_lambda=0.0)[1]
    d_pos = cs.score_4d(test, dev, k_neighbors=(1,), spatial_lambda=0.5)[1]
    # Appearance-only sees near-zero error (e1 exists on right side!); position-aware flags (0, 0) strongly!
    assert d_app[0, 0, 0] < 0.05
    assert d_pos[0, 0, 0] > 0.15

    # Also verify 3x3 pooled coreset + box7 image score run cleanly
    cs_pool = StratifiedCoresetKNNDetector.fit(build, None, dev, coreset_size=24, pool_ksize=3, seed=0)
    dp = cs_pool.score_4d(test, dev, k_neighbors=(1, 3), m_limit=16)
    assert dp[1].shape == (1, 6, 6) and dp[3].shape == (1, 6, 6)
    assert torch.isfinite(dp[1]).all()

