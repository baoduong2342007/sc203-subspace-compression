"""Comprehensive mathematical & engineering unit tests for sc203_bplus (runs on CPU in <10s)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from sc203_bplus.ablation_heads import nested_subsample_indices, run_v3_system_ablation_variant
from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.metrics import (
    ExtendedLocalization,
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    evaluate_predictions,
    exact_aupro_reference,
    paired_image_bootstrap,
)
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    dct2_matrix,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    principal_angle_sin_max,
    quantize_pack_int4_columns,
    score_multiscale_bank,
    score_single_scale_tokens,
    unpack_dequant_int4_columns,
)


def _make_synthetic_tokens(n_imgs: int, side: int, dim: int, rank: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n_tok = n_imgs * side * side
    u, _ = torch.linalg.qr(torch.randn(dim, rank, generator=g))
    coeffs = torch.randn(n_tok, rank, generator=g) * torch.linspace(5.0, 1.0, rank)
    noise = torch.randn(n_tok, dim, generator=g) * 0.05
    x = coeffs @ u.T + noise + torch.randn(1, dim, generator=g) * 0.5
    return x.reshape(n_imgs, side * side, dim)


def test_top_vs_minor_exact_equivalence_both_regimes():
    """Verify ||z - (z U_top) U_top^T||^2 == ||z U_minor||^2 for both k < D-k and k > D-k."""
    dev = torch.device("cpu")
    for rank, expected_side in [(12, "top"), (48, "minor")]:
        build = _make_synthetic_tokens(6, 6, dim=64, rank=rank, seed=rank)
        test = _make_synthetic_tokens(4, 6, dim=64, rank=rank, seed=rank + 100)
        sp = fit_pca_spectrum(build, device=dev, ev_threshold=0.99)
        assert sp.adaptive_side == expected_side

        cfg_top = SubspaceCodecConfig(side_mode="top", codec="fp16", use_qr=True)
        cfg_min = SubspaceCodecConfig(side_mode="minor", codec="fp16", use_qr=True)
        cfg_adp = SubspaceCodecConfig(side_mode="adaptive", codec="fp16", use_qr=True)

        enc_top = encode_class_bank([sp], cfg_top)
        enc_min = encode_class_bank([sp], cfg_min)
        enc_adp = encode_class_bank([sp], cfg_adp)

        l_top = load_class_bank(enc_top["payload"], dev, true_bases=enc_top["true_bases"])
        l_min = load_class_bank(enc_min["payload"], dev, true_bases=enc_min["true_bases"])
        l_adp = load_class_bank(enc_adp["payload"], dev, true_bases=enc_adp["true_bases"])

        m_top = score_single_scale_tokens(test, l_top["heads"][0], dev)
        m_min = score_single_scale_tokens(test, l_min["heads"][0], dev)
        m_adp = score_single_scale_tokens(test, l_adp["heads"][0], dev)

        # FP16 introduces ~1e-3 quantization error; relative diff must be tiny
        rel_diff = (m_top - m_min).abs().max().item() / max(m_top.abs().max().item(), 1.0)
        assert rel_diff < 5e-3
        # Adaptive must match its chosen branch BIT-FOR-BIT!
        expected = m_top if expected_side == "top" else m_min
        assert torch.allclose(m_adp, expected, atol=1e-6, rtol=0.0)


def test_dct2_orthonormality_and_right_invariance():
    """Verify C_n^T C_n == I_n and span(C_D^T (C_D U C_m^T)) == span(U) with sin(theta_max) < 1e-5."""
    for d, m in [(64, 17), (95, 24), (768, 128)]:
        c_d = dct2_matrix(d)
        c_m = dct2_matrix(m)
        assert torch.allclose(c_d.T @ c_d, torch.eye(d), atol=1e-5)
        assert torch.allclose(c_m.T @ c_m, torch.eye(m), atol=1e-5)

        g = torch.Generator().manual_seed(d + m)
        u, _ = torch.linalg.qr(torch.randn(d, m, generator=g))
        v = (c_d @ u) @ c_m.T
        u_rec = c_d.T @ v
        q_rec, _ = torch.linalg.qr(u_rec, mode="reduced")
        assert principal_angle_sin_max(u, q_rec) < 1e-5


def test_int4_packing_even_and_odd_dims_and_dct_outlier_gain():
    """Verify INT4 nibble pack/unpack for even & odd D and that 2D-DCT crushes channel outliers."""
    dev = torch.device("cpu")
    for dim in (64, 65, 768):
        g = torch.Generator().manual_seed(dim)
        x = torch.randn(dim, 16, generator=g)
        packed, sc = quantize_pack_int4_columns(x)
        assert packed.shape == ((dim + 1) // 2, 16)
        assert packed.dtype == np.uint8
        x_hat = unpack_dequant_int4_columns(packed, sc, dim, dev)
        assert x_hat.shape == (dim, 16)
        # Re-packing already-quantized values must round-trip closely
        p2, s2 = quantize_pack_int4_columns(x_hat)
        x_hat2 = unpack_dequant_int4_columns(p2, s2, dim, dev)
        assert (x_hat - x_hat2).abs().max().item() < 1e-2

    # Construct a DINOv2-like orthonormal basis with spiky channel outliers
    dim, m = 128, 32
    g = torch.Generator().manual_seed(7)
    raw = torch.randn(dim, m, generator=g) * 0.1
    raw[0, :] *= 20.0
    raw[1, :] *= 15.0
    u, _ = torch.linalg.qr(raw, mode="reduced")

    p_raw, s_raw = quantize_pack_int4_columns(u)
    q_raw, _ = torch.linalg.qr(unpack_dequant_int4_columns(p_raw, s_raw, dim, dev), mode="reduced")
    sin_raw = principal_angle_sin_max(u, q_raw)

    c_d, c_m = dct2_matrix(dim), dct2_matrix(m)
    p_dct, s_dct = quantize_pack_int4_columns((c_d @ u) @ c_m.T)
    q_dct, _ = torch.linalg.qr(c_d.T @ unpack_dequant_int4_columns(p_dct, s_dct, dim, dev), mode="reduced")
    sin_dct = principal_angle_sin_max(u, q_dct)
    assert sin_dct < sin_raw


def test_288_kib_worst_case_full_rank_bound_and_strict_raw_budgets():
    """Verify B/14 (D=768) 2-scale adaptive INT4 basis <= 288 KiB ALWAYS and hard caps never exceed by 1 byte."""
    dev = torch.device("cpu")
    # Worst-case spectrum where k_top == 384 (exact half of 768) on both scales
    g = torch.Generator().manual_seed(123)
    evecs = torch.eye(768, dtype=torch.float32)
    evals = torch.ones(768, dtype=torch.float64)
    from sc203_bplus.subspace_codec import PCASpectrum

    sp_worst = PCASpectrum(
        mu=torch.zeros(768),
        evals=evals,
        evecs=evecs,
        k_top=384,
        dim=768,
        n_tokens=1000,
        ev_threshold=0.99,
    )
    cfg_full = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", budget_bytes=None)
    enc_full = encode_class_bank([sp_worst, sp_worst], cfg_full)
    assert enc_full["basis_only_bytes"] == 288 * 1024
    assert enc_full["raw_bytes"] < 300 * 1024
    assert enc_full["feasible"] is True

    # Strict budget enforcement for 64 / 128 / 256 / 512 KiB across all codecs & allocation modes
    for cap_kib in (64, 128, 256, 512):
        cap = cap_kib * 1024
        for codec in ("fp16", "int8", "int4_raw", "int4_dct"):
            for alloc in ("equal", "rank_proportional"):
                cfg = SubspaceCodecConfig(
                    side_mode="adaptive", codec=codec, budget_bytes=cap, allocation_mode=alloc
                )
                enc = encode_class_bank([sp_worst, sp_worst], cfg)
                assert enc["feasible"] is True
                assert enc["raw_bytes"] <= cap

    # Impossible tiny budget (100 bytes) must be flagged infeasible
    cfg_tiny = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", budget_bytes=100)
    enc_tiny = encode_class_bank([sp_worst, sp_worst], cfg_tiny)
    assert enc_tiny["feasible"] is False

    # Reload round-trip check
    loaded = load_class_bank(enc_full["payload"], dev, true_bases=enc_full["true_bases"])
    assert all(not d["rank_deficient"] for d in loaded["diagnostics"])
    assert all(d["orthonorm_fro_err"] < 1e-4 for d in loaded["diagnostics"])


def test_metrics_min_small_area_no_zero_div_and_paired_bootstrap():
    """Verify eligible-first Q25 prevents div-by-zero on 1px-heavy masks & paired bootstrap delta==0 for identical maps."""
    dev = torch.device("cpu")
    masks = np.zeros((10, 32, 32), dtype=bool)
    # 8 regions of 1 px (so overall Q25 = 1 px!) + 2 larger regions of 9 px and 25 px
    for i in range(8):
        masks[i, 5 + i, 5] = True
    masks[8, 10:13, 10:13] = True  # 9 px
    masks[9, 15:20, 15:20] = True  # 25 px

    rng = np.random.default_rng(0)
    maps = rng.random((10, 32, 32)).astype(np.float32)
    maps[masks] += 1.5
    labels = np.ones(10, dtype=np.int64)
    labels[0] = 0
    masks[0] = False

    for min_area in (0, 4, 16, 100):
        res = evaluate_predictions(labels, masks, maps.max(axis=(1, 2)), maps, dev, min_small_area=min_area)
        assert np.isfinite(res["aupro_05"])
        if min_area == 4:
            assert res["small_regions"] >= 1
            assert res["small_aupro_05"] is not None
        if min_area == 100:
            assert res["small_regions"] == 0
            assert res["small_aupro_05"] is None

    # Paired bootstrap on identical maps must yield exactly 0.0 pp CI!
    boot = paired_image_bootstrap(
        [{"category": "cat0", "masks": masks, "maps_a": maps, "maps_b": maps}],
        n_resamples=500,
        seed=42,
    )
    assert abs(boot["macro_delta_mean_pp"]) < 1e-9
    assert abs(boot["macro_ci95_low_pp"]) < 1e-9
    assert abs(boot["macro_ci95_high_pp"]) < 1e-9


def test_v3_system_ablation_and_nested_subsampling():
    """Verify M5 system ablation subtracts head bytes strictly under budget & nested_subsample_indices nests cleanly."""
    dev = torch.device("cpu")
    b0 = _make_synthetic_tokens(8, 6, 64, 16, seed=1)
    b1 = _make_synthetic_tokens(8, 12, 64, 24, seed=2)
    c0 = _make_synthetic_tokens(4, 6, 64, 16, seed=3)
    c1 = _make_synthetic_tokens(4, 12, 64, 24, seed=4)
    t0 = _make_synthetic_tokens(4, 6, 64, 16, seed=5)
    t1 = _make_synthetic_tokens(4, 12, 64, 24, seed=6)
    sp0 = fit_pca_spectrum(b0, device=dev)
    sp1 = fit_pca_spectrum(b1, device=dev)

    cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", budget_bytes=128 * 1024)
    res = run_v3_system_ablation_variant(
        [sp0, sp1], [b0, b1], [c0, c1], [t0, t1], cfg, dev,
        alpha=0.16, use_context=True, use_blur=True, global_mode="none",
        subtract_head_from_budget=True, out_size=(32, 32),
    )
    assert res["feasible"] is True
    assert res["raw_bytes"] <= 128 * 1024
    assert res["head_bytes"] > 0
    assert torch.isfinite(res["scores"]).all()
    assert torch.isfinite(res["maps"]).all()

    subs = nested_subsample_indices(500, (256, 128, 64, 16), seed=0)
    assert len(subs[256]) == 256 and len(subs[128]) == 128
    assert set(subs[16]).issubset(set(subs[64]))
    assert set(subs[64]).issubset(set(subs[128]))
    assert set(subs[128]).issubset(set(subs[256]))


def test_atomic_checkpoint_hash_verification(tmp_path: Path):
    ckpt = AtomicDriveCheckpoint(tmp_path / "runs")
    key = {"ds": "mvtec", "cat": "bottle", "cfg": "v3"}
    assert not ckpt.is_done("mvtec/bottle", key)
    ckpt.save("mvtec/bottle", key, {"aupro_05": 0.85})
    assert ckpt.is_done("mvtec/bottle", key)
    assert ckpt.load("mvtec/bottle", key)["aupro_05"] == 0.85

    # Changing key must NOT hit stale cache
    assert not ckpt.is_done("mvtec/bottle", {"ds": "mvtec", "cat": "bottle", "cfg": "v3_changed"})

    # Corrupting JSON payload must invalidate checkpoint
    (tmp_path / "runs" / "mvtec__bottle.json").write_text('{"aupro_05": 0.01}', encoding="utf-8")
    assert not ckpt.is_done("mvtec/bottle", key)


def test_bootstrap_evaluator_matches_exact_reference_including_ties_and_skewed_resamples():
    """Verify fixed multi-zone bootstrap AUPRO matches all-unique-threshold reference even under ties & extreme tail skew."""
    dev = torch.device("cpu")
    rng = np.random.default_rng(1234)
    n_imgs, h, w = 16, 24, 24
    masks = np.zeros((n_imgs, h, w), dtype=bool)
    maps = rng.normal(0.0, 1.0, size=(n_imgs, h, w)).astype(np.float32)

    # Create heavy cross-image background shift (images 0..3 have very high background scores,
    # images 4..15 have lower background scores — dropping images 0..3 previously truncated fpr < 0.05!)
    maps[:4] += 2.5
    for i in range(4, n_imgs):
        masks[i, 8:12, 8:12] = True
        maps[i, 8:12, 8:12] += 2.2
    # Quantize to 0.05 steps to introduce heavy ties
    maps = np.round(maps * 20.0) / 20.0

    ref_full = exact_aupro_reference(masks, maps, fpr_cap=0.05)
    ev_full = ExtendedLocalization(masks).on_device(dev).evaluate_device(torch.as_tensor(maps, device=dev))["aupro_05"]
    assert abs(ref_full - ev_full) < 1e-4

    bg_c, bg_t, reg_o, reg_c = _fast_aupro_curve_per_image(masks, maps, fpr_cap=0.05, n_bins=512)
    w_uniform = np.ones((1, n_imgs), dtype=np.float64)
    fast_full = float(_integrate_pro_batch(bg_c, bg_t, reg_o, reg_c, w_uniform, fpr_cap=0.05)[0])
    assert abs(fast_full - ref_full) < 1.5e-3

    # Extreme skewed resample: drop all 4 high-bg images, repeat remaining images with varied multiplicities
    w_skew = np.array([[0, 0, 0, 0, 3, 2, 1, 2, 0, 3, 1, 1, 2, 0, 1, 0]], dtype=np.float64)
    fast_skew = float(_integrate_pro_batch(bg_c, bg_t, reg_o, reg_c, w_skew, fpr_cap=0.05)[0])
    # Expand exact resampled dataset for reference check
    rep_idx = np.repeat(np.arange(n_imgs), w_skew[0].astype(int))
    ref_skew = exact_aupro_reference(masks[rep_idx], maps[rep_idx], fpr_cap=0.05)
    assert abs(fast_skew - ref_skew) < 2.0e-3

    # Verify fpr curve strictly brackets 0.05 on the skewed resample
    tot_bg = float((w_skew @ bg_t)[0])
    fpr_curve = (w_skew @ bg_c)[0] / tot_bg
    assert fpr_curve[0] <= 0.05 and fpr_curve[-1] >= 0.05


def test_alpha_none_head_free_matches_raw_score_multiscale_bank_and_timing_breakdown():
    """Confirm alpha=None takes the exact zero-calibration head-free branch and load_breakdown_ms sums to load_ms."""
    dev = torch.device("cpu")
    b0 = _make_synthetic_tokens(6, 6, 64, 16, seed=11)
    b1 = _make_synthetic_tokens(6, 12, 64, 24, seed=12)
    t0 = _make_synthetic_tokens(4, 6, 64, 16, seed=13)
    t1 = _make_synthetic_tokens(4, 12, 64, 24, seed=14)
    sp0 = fit_pca_spectrum(b0, device=dev)
    sp1 = fit_pca_spectrum(b1, device=dev)

    cfg = SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None, blur_sigma=4.0, blur_ksize=3)
    enc = encode_class_bank([sp0, sp1], cfg)
    ld = load_class_bank(enc["payload"], dev, compute_diagnostics=False)
    bd = ld["load_breakdown_ms"]
    assert abs(bd["total_ms"] - (bd["deserialize_ms"] + bd["dequant_dct_ms"] + bd["qr_ms"])) < 1e-6
    assert abs(bd["total_ms"] - ld["load_ms"]) < 1e-6
    raw_sc, raw_mp = score_multiscale_bank([t0, t1], ld, dev, out_size=(32, 32), blur_ksize=3, blur_sigma=4.0)

    # Pass garbage zeros for cal_tokens — alpha=None MUST ignore cal_tokens completely!
    zeros0 = torch.zeros_like(t0)
    zeros1 = torch.zeros_like(t1)
    ab = run_v3_system_ablation_variant(
        [sp0, sp1], [b0, b1], [zeros0, zeros1], [t0, t1], cfg, dev,
        alpha=None, use_context=False, use_blur=True, blur_sigma=4.0,
        global_mode="none", subtract_head_from_budget=False, out_size=(32, 32),
    )
    assert ab["head_bytes"] == 0
    assert ab["raw_bytes"] == enc["raw_bytes"]
    assert torch.allclose(ab["maps"], raw_mp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ab["scores"], raw_sc, atol=1e-5, rtol=1e-5)


def test_mechanism_decomposition_exact_identities_and_fp32_bands(tmp_path: Path):
    """Verify exact weighted-bin AUPRO identity, exact recall-bin AP sum, FP32 band identities, QR, and TIFF export."""
    from PIL import Image
    from sc203_bplus.datasets_extra import export_mvtec_ad2_tiff_maps
    from sc203_bplus.metrics import pixel_auroc_and_ap_device
    from sc203_bplus.runners.stage5_posthoc_mechanism_and_qr import (
        AREA_BINS,
        _fp32_band_map,
        evaluate_mechanism_decomposition,
    )

    dev = torch.device("cpu")
    rng = np.random.default_rng(77)
    # 6 images of 100x100 = 10,000 px:
    # small < 0.2% (<20 px), med 0.2-1.0% (20..99 px), large >= 1.0% (>=100 px)
    masks = np.zeros((6, 100, 100), dtype=bool)
    masks[1, 10:13, 10:13] = True     # 9 px (0.09% -> small)
    masks[2, 20:24, 20:23] = True     # 12 px (0.12% -> small)
    masks[3, 30:37, 30:37] = True     # 49 px (0.49% -> med)
    masks[4, 40:48, 40:48] = True     # 64 px (0.64% -> med)
    masks[5, 50:65, 50:65] = True     # 225 px (2.25% -> large)

    maps = rng.normal(0.0, 1.0, size=(6, 100, 100)).astype(np.float32)
    maps[masks] += 2.0
    maps = np.round(maps * 50.0) / 50.0  # introduce tied scores

    dec = evaluate_mechanism_decomposition(masks, maps, fpr_cap=0.05, n_recall_bins=10)
    ev = ExtendedLocalization(masks).on_device(dev).evaluate_device(torch.as_tensor(maps, device=dev))
    _, exact_ap = pixel_auroc_and_ap_device(masks, torch.as_tensor(maps, device=dev))

    # Identity 1: exact AUPRO@0.05 match & weighted bin average == AUPRO_all
    assert abs(dec["aupro_05"] - ev["aupro_05"]) < 1e-6
    w_sum = sum(dec["bin_counts"][b] * dec["bin_aupro_05"][b] for b, _, _ in AREA_BINS if dec["bin_counts"][b] > 0)
    assert sum(dec["bin_counts"].values()) == dec["n_regions"] == 5
    assert abs(w_sum / dec["n_regions"] - dec["aupro_05"]) < 1e-6

    # Identity 2: exact Pixel AP match & sum of 10 recall bins == exact AP
    assert abs(dec["pixel_ap"] - exact_ap) < 1e-6
    assert abs(sum(dec["ap_recall_bins"]) - exact_ap) < 1e-6

    # Identity 3: FP32 band algebra s_T = s_0 + Delta_top and s_M = s_0 - Delta_minor
    build = _make_synthetic_tokens(6, 6, dim=64, rank=44, seed=21)
    test = _make_synthetic_tokens(4, 6, dim=64, rank=44, seed=22)
    sp = fit_pca_spectrum(build, device=dev, ev_threshold=0.99)
    mt = max(1, sp.k_top - 8)
    mc = max(1, sp.k_minor - 4)
    s0 = _fp32_band_map(test, sp, sp.k_top, sp.dim, dev, out_size=(24, 24), blur_sigma=0.0)
    dt = _fp32_band_map(test, sp, mt, sp.k_top, dev, out_size=(24, 24), blur_sigma=0.0)
    dm = _fp32_band_map(test, sp, sp.k_top, sp.dim - mc, dev, out_size=(24, 24), blur_sigma=0.0)
    sT_direct = _fp32_band_map(test, sp, mt, sp.dim, dev, out_size=(24, 24), blur_sigma=0.0)
    sM_direct = _fp32_band_map(test, sp, sp.dim - mc, sp.dim, dev, out_size=(24, 24), blur_sigma=0.0)
    assert torch.allclose(s0 + dt, sT_direct, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s0 - dm, sM_direct, atol=1e-4, rtol=1e-4)

    # Identity 4: QR improves orthonormality error on INT4 DCT
    enc_q1 = encode_class_bank([sp], SubspaceCodecConfig("adaptive", "int4_dct", use_qr=True))
    enc_q0 = encode_class_bank([sp], SubspaceCodecConfig("adaptive", "int4_dct", use_qr=False))
    ld_q1 = load_class_bank(enc_q1["payload"], dev, true_bases=enc_q1["true_bases"])
    ld_q0 = load_class_bank(enc_q0["payload"], dev, true_bases=enc_q0["true_bases"])
    assert ld_q1["diagnostics"][0]["orthonorm_fro_err"] < 1e-4
    assert ld_q0["diagnostics"][0]["orthonorm_fro_err"] > ld_q1["diagnostics"][0]["orthonorm_fro_err"]

    # Identity 5: MVTec AD 2 float16 TIFF export round-trips cleanly
    img_p = tmp_path / "000.png"
    Image.new("RGB", (36, 28)).save(img_p)
    written = export_mvtec_ad2_tiff_maps(
        np.random.rand(1, 16, 16).astype(np.float32), [img_p], tmp_path / "tiffs",
        binarize_threshold=0.5, bin_out_dir=tmp_path / "bins",
    )
    assert len(written) == 1 and written[0].is_file() and (tmp_path / "bins" / "000.png").is_file()


def test_calibrated_heatmap_scale_invariance_across_top_and_minor():
    """Verify normal-quantile calibration aligns models with 50x raw scale mismatch (top vs minor truncation)."""
    from sc203_bplus.visualization import (
        calibrate_heatmap_by_normal_quantiles,
        shared_calibrated_vmax,
    )

    rng = np.random.default_rng(1234)
    cal_base = np.abs(rng.normal(1.0, 0.3, size=(12, 32, 32))).astype(np.float32)
    test_base = np.abs(rng.normal(1.0, 0.3, size=(32, 32))).astype(np.float32)
    test_base[10:13, 10:13] += 4.0  # tiny localized defect

    # Simulate truncated top-INT8 (50x raw scale + offset) vs truncated minor/adaptive (0.1x raw scale)
    z_top = calibrate_heatmap_by_normal_quantiles(50.0 * test_base + 12.0, 50.0 * cal_base + 12.0)
    z_min = calibrate_heatmap_by_normal_quantiles(0.1 * test_base - 0.5, 0.1 * cal_base - 0.5)

    assert np.allclose(z_top, z_min, atol=1e-4, rtol=1e-4)
    # Normal calibration distribution maps to median ~= 0.0 and 99th pct ~= 1.0
    z_cal = calibrate_heatmap_by_normal_quantiles(cal_base, cal_base)
    assert abs(float(np.percentile(z_cal, 50.0))) < 1e-4
    assert abs(float(np.percentile(z_cal, 99.0)) - 1.0) < 1e-4

    # Shared calibrated vmax is bounded and robust to a single extreme outlier map
    outlier = z_top * 100.0
    vmax = shared_calibrated_vmax([z_top, z_min, z_min, outlier], min_vmax=2.0, max_vmax=8.0)
    assert 2.0 <= vmax <= 8.0
