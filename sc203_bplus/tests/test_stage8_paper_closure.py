"""CPU unit tests for SC203 Stage 8 Paper Closure Suite (strictly additive)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sc203_bplus.runners.stage7_v3_optim import (
    _reconstruct_pre_qr_basis_from_sc3b,
    compute_build_cov_f64,
    verify_stage4_core_hashes,
)
from sc203_bplus.stage8_baselines import (
    _score_single_scale_1nn_exact,
    _score_single_scale_pq_adc,
    decode_pq_bank_vectors,
    encode_and_score_single_scale_subspace,
    encode_and_score_twoscale_fp16_subspace,
    encode_and_score_weighted_minor_lw,
    encode_coreset_int8_bank,
    encode_coreset_pq_bank,
    encode_diag_lw_bank,
    encode_full_mahalanobis_lw_bank,
    encode_mean_only_bank,
    encode_rp_pca_bank,
    fit_ledoit_wolf_cov_f64,
    greedy_kcenter_coreset_indices,
    load_coreset_bank,
    load_coreset_pq_bank,
    load_rp_pca_bank,
    pack_pq_codes,
    pq_packed_row_bytes,
    score_coreset_bank,
    score_coreset_pq_bank,
    score_diag_lw_bank,
    score_full_mahalanobis_lw_bank,
    score_mean_only_bank,
    score_rp_pca_bank,
    unpack_pq_codes,
)
from sc203_bplus.stage8_mechanisms import (
    compute_dead_zone_stats,
    compute_post_qr_leakage_and_bound,
    compute_second_moment_about_mu_f64,
    encode_stage8_subspace_bank,
    entropy_coding_audit,
    identity_index_bootstrap_diagnostic,
    load_kolektorsdd2_split,
    make_spectrum_for_tau,
    quantize_s1_diagh_clip_columns,
    quantize_s2_gptq_generalized,
    score_multiscale_with_controls,
    stratified_class_level_inference,
    verify_diag_h_bitwise_gate,
)
from sc203_bplus.subspace_codec import (
    dct2_matrix,
    deserialize_class_bank,
    fit_pca_spectrum,
    load_class_bank,
)


def _synthetic_tokens(n_imgs: int = 8, side_p: int = 4, dim: int = 48, seed: int = 42) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Anisotropic spectrum so PCA top/minor split is realistic
    scales = torch.logspace(1.0, -1.5, steps=dim, dtype=torch.float32)
    z = torch.randn((n_imgs, side_p * side_p, dim), generator=g, dtype=torch.float32) * scales[None, None, :]
    q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g, dtype=torch.float32))
    return (z @ q.T).contiguous()


def test_pq_bit_packing_exact_roundtrip():
    rng = np.random.default_rng(123)
    for k_c, expected_b in ((16, 16), (32, 20), (64, 24), (256, 32)):
        assert pq_packed_row_bytes(32, k_c) == expected_b
        codes = rng.integers(0, k_c, size=(37, 32), dtype=np.uint8)
        packed = pack_pq_codes(codes, k_c)
        assert packed.shape == (37, expected_b)
        unpacked = unpack_pq_codes(packed, 32, k_c)
        assert np.array_equal(unpacked, codes), f"Round-trip failed for K={k_c}"


def test_coreset_int8_byte_cap_and_exact_1nn():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(6, 4, 48, seed=1)
    b1 = _synthetic_tokens(6, 4, 48, seed=2)
    t0 = _synthetic_tokens(3, 4, 48, seed=3)
    t1 = _synthetic_tokens(3, 4, 48, seed=4)

    idx0, _ = greedy_kcenter_coreset_indices(b0, 40, device=dev, proj_dim=16, seed=7)
    idx1, _ = greedy_kcenter_coreset_indices(b1, 40, device=dev, proj_dim=16, seed=8)
    ord_bank = [b0.reshape(-1, 48)[idx0], b1.reshape(-1, 48)[idx1]]

    cap = 2048
    enc = encode_coreset_int8_bank(ord_bank, budget_bytes=cap, codec="int8")
    assert enc["feasible"] is True
    assert enc["raw_bytes"] <= cap
    assert enc["slack_bytes"] == cap - enc["raw_bytes"]

    ld = load_coreset_bank(enc["payload"], dev)
    # Verify exact chunked 1-NN matches torch.cdist
    m_chunk = _score_single_scale_1nn_exact(t0, ld["heads"][0], dev, query_chunk=7, bank_chunk=5).reshape(-1)
    m_ref = torch.cdist(t0.reshape(-1, 48), ld["heads"][0]["bank"]).amin(dim=1)
    assert float((m_chunk - m_ref).abs().max().item()) < 1e-4

    sc, mp = score_coreset_bank([t0, t1], ld, dev)
    assert sc.shape == (3,) and mp.shape == (3, 224, 224)
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()


def test_coreset_pq_byte_cap_and_adc_exactness():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(10, 4, 48, seed=11)
    b1 = _synthetic_tokens(10, 4, 48, seed=12)
    t0 = _synthetic_tokens(2, 4, 48, seed=13)
    t1 = _synthetic_tokens(2, 4, 48, seed=14)
    ord_bank = [b0.reshape(-1, 48)[:120], b1.reshape(-1, 48)[:120]]

    for k_c in (16, 32):
        cap = 8192
        enc = encode_coreset_pq_bank(ord_bank, budget_bytes=cap, m_sub=8, k_centroids=k_c, device=dev, n_iters=10, seed=5)
        assert enc["feasible"] is True
        assert enc["raw_bytes"] <= cap
        ld = load_coreset_pq_bank(enc["payload"], dev)

        # ADC distance MUST match exact torch.cdist against explicitly decoded PQ centroids
        adc_d = _score_single_scale_pq_adc(t0, ld["heads"][0], dev, query_chunk=5, bank_chunk=7).reshape(-1)
        recon_b = decode_pq_bank_vectors(ld["heads"][0])
        ref_d = torch.cdist(t0.reshape(-1, 48), recon_b).amin(dim=1)
        assert float((adc_d - ref_d).abs().max().item()) < 1e-4

        sc, mp = score_coreset_pq_bank([t0, t1], ld, dev)
        assert sc.shape == (2,) and mp.shape == (2, 224, 224)
        assert torch.isfinite(mp).all()


def test_rp_pca_and_single_scale_subspace_byte_caps():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(8, 4, 48, seed=21)
    b1 = _synthetic_tokens(8, 4, 48, seed=22)
    t0 = _synthetic_tokens(2, 4, 48, seed=23)
    t1 = _synthetic_tokens(2, 4, 48, seed=24)

    enc_rp = encode_rp_pca_bank([b0, b1], budget_bytes=4096, device=dev, seed=9)
    assert enc_rp["feasible"] is True and enc_rp["raw_bytes"] <= 4096
    sc_rp, mp_rp = score_rp_pca_bank([t0, t1], load_rp_pca_bank(enc_rp["payload"], dev), dev)
    assert sc_rp.shape == (2,) and torch.isfinite(mp_rp).all()

    sps = [fit_pca_spectrum(b0, device=dev), fit_pca_spectrum(b1, device=dev)]
    enc_ss, sc_ss, mp_ss = encode_and_score_single_scale_subspace(
        sps[0], t0, side_mode="adaptive", codec="int8", budget_bytes=1536, device=dev
    )
    assert enc_ss["raw_bytes"] <= 1536 and torch.isfinite(mp_ss).all()

    enc_2f, sc_2f, mp_2f = encode_and_score_twoscale_fp16_subspace(
        sps, [t0, t1], side_mode="top", budget_bytes=2048, device=dev
    )
    assert enc_2f["raw_bytes"] <= 2048 and torch.isfinite(mp_2f).all()


def test_bitwise_diag_h_gate_and_stage7_s2_parity():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(10, 4, 48, seed=31)
    sp = fit_pca_spectrum(b0, device=dev)
    _, cov = compute_build_cov_f64(b0, device=dev)
    u_m = sp.evecs[:, sp.dim - max(4, sp.k_minor) :]

    gate = verify_diag_h_bitwise_gate(u_m, cov, gamma=0.01)
    assert gate["passed"] is True, f"Bitwise gate failed: {gate}"
    assert gate["diag_eq_eye"] is True
    assert gate["diag_eq_h0"] is True
    assert gate["diag_eq_rtn_f64"] is True
    assert gate["h1_eq_stage7_s2"] is True


def test_s2_generalized_variants_and_tau_monotonicity():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(10, 4, 48, seed=41)
    b1 = _synthetic_tokens(10, 4, 48, seed=42)
    t0 = _synthetic_tokens(2, 4, 48, seed=43)
    t1 = _synthetic_tokens(2, 4, 48, seed=44)
    sps = [fit_pca_spectrum(b0, device=dev), fit_pca_spectrum(b1, device=dev)]
    covs = [compute_build_cov_f64(b0, device=dev)[1], compute_build_cov_f64(b1, device=dev)[1]]

    # Tau monotonicity
    ks = [make_spectrum_for_tau(sps[0], tau).k_top for tau in (0.85, 0.90, 0.95, 0.99)]
    assert ks == sorted(ks)

    # S1-diagH, H_0.5, S1+S2, raw_gptq, dct2d_gptq, gamma=0.0, actorder modes
    p_dh, s_dh, d_dh = quantize_s1_diagh_clip_columns(sps[0].evecs[:, -6:], covs[0])
    assert p_dh.shape == (24, 6) and s_dh.shape == (6,) and 0.6 <= d_dh["mean_alpha"] <= 1.0

    for kw in (
        dict(transform="left_dct", solver="gptq", hessian_mode="interp", offdiag_lambda=0.5),
        dict(transform="left_dct", solver="gptq", use_s1_clip=True),
        dict(transform="raw", solver="gptq"),
        dict(transform="dct_2d", solver="gptq"),
        dict(transform="left_dct", solver="gptq", gamma=0.0, order_mode="natural"),
        dict(transform="left_dct", solver="gptq", gamma=0.1, order_mode="asc"),
    ):
        enc = encode_stage8_subspace_bank(sps, covs, budget_bytes=2048, **kw)
        assert enc["feasible"] is True and enc["raw_bytes"] <= 2048
        ld = load_class_bank(enc["payload"], dev)
        sc, mp = score_multiscale_with_controls([t0, t1], ld, dev, blur_mode="box3", scale_weights=(0.5, 0.5))
        assert torch.isfinite(sc).all() and torch.isfinite(mp).all()


def test_theorem_m1_dead_zone_exact_1hot_vs_spiky_tail():
    dim = 768
    # Exact 1-hot vector -> dead-zone energy MUST be exactly 0.0!
    e1 = torch.zeros((dim, 1), dtype=torch.float64)
    e1[0, 0] = 1.0
    dz_1hot = compute_dead_zone_stats(e1, levels=7)
    assert abs(dz_1hot["peak_to_l2_max"] - 1.0) < 1e-12
    assert dz_1hot["rho_dead_exact_max"] == 0.0

    # Spiky-plus-random-sign-tail (peak = 0.9548) -> entire tail energy 1 - 0.9548^2 wiped in dead zone!
    peak = 0.9548
    tail_val = (1.0 - peak * peak) ** 0.5 / ((dim - 1) ** 0.5)
    rng = np.random.default_rng(20308)
    signs = torch.as_tensor(rng.choice([-1.0, 1.0], size=dim), dtype=torch.float64)
    spiky = (signs * tail_val).unsqueeze(1)
    spiky[0, 0] = peak
    dz_spiky = compute_dead_zone_stats(spiky, levels=7)
    expected_dead = 1.0 - peak * peak
    assert abs(dz_spiky["rho_dead_exact_max"] - expected_dead) < 1e-9

    # Left-DCT rotation collapses peak_to_l2 and wipes out dead-zone collapse!
    rot = dct2_matrix(dim, dtype=torch.float64) @ spiky
    dz_rot = compute_dead_zone_stats(rot, levels=7)
    assert dz_rot["peak_to_l2_max"] < 0.15
    assert dz_rot["rho_dead_exact_max"] < 0.02


def test_theorem_m3_post_qr_leakage_identity_and_bound():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(12, 4, 48, seed=51)
    t_norm = _synthetic_tokens(4, 4, 48, seed=52)
    sp = fit_pca_spectrum(b0, device=dev)
    _, cov = compute_build_cov_f64(b0, device=dev)
    m_build = compute_second_moment_about_mu_f64(b0, sp.mu, device=dev)
    m_test = compute_second_moment_about_mu_f64(t_norm, sp.mu, device=dev)

    enc = encode_stage8_subspace_bank([sp], [cov], budget_bytes=None, scale_weights=(1.0,), solver="gptq")
    ld = load_class_bank(enc["payload"], dev)
    hdr, s_arrs, _ = deserialize_class_bank(enc["payload"])
    sm = hdr["scales"][0]
    m_cols = int(sm["m"])
    ret_idx = np.arange(sp.dim - m_cols, sp.dim, dtype=np.int64)
    u_pre = _reconstruct_pre_qr_basis_from_sc3b(sm, s_arrs[0])

    lk = compute_post_qr_leakage_and_bound(sp, ret_idx, u_pre, ld["heads"][0]["Q"], m_build, m_test, dev)
    # PCASpectrum stores evecs/mu in float32 (~1e-7 relative precision)
    assert lk["build_identity_residual"] < 1e-5 * max(1.0, float(torch.trace(m_build).item()))
    assert lk["m3_bound_holds"] == 1.0
    assert lk["build_tr_delta"] <= lk["m3_bound_perp"] + 1e-9
    assert lk["m3_bound_perp"] <= lk["m3_bound_full"] + 1e-9
    # Verify exact cov_shift decomposition: test_normal_mean_delta == build_tr_delta + cov_shift_term
    assert abs(lk["test_normal_mean_delta"] - (lk["build_tr_delta"] + lk["cov_shift_term"])) < 1e-10


def test_entropy_coding_and_identity_bootstrap_diagnostic():
    rng = np.random.default_rng(77)
    payload = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    ent = entropy_coding_audit(payload, repeats=3)
    assert ent["raw_bytes"] == 4096 and ent["zlib_bytes"] > 0

    masks = np.zeros((6, 16, 16), dtype=bool)
    masks[3:, 6:10, 6:10] = True
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    maps_a = rng.normal(0.0, 1.0, size=(6, 16, 16)).astype(np.float32)
    maps_a[masks] += 3.0
    maps_b = rng.normal(0.0, 1.0, size=(6, 16, 16)).astype(np.float32)
    maps_b[masks] += 2.0

    diag = identity_index_bootstrap_diagnostic(masks, maps_a, maps_b, labels=labels, n_resamples=200, seed=0)
    assert np.isfinite(diag["exact_delta_pp"])
    assert np.isfinite(diag["grid_approx_err_pp"])
    assert abs(diag["grid_approx_err_pp"]) < 1.0
    assert diag["mc_se_pp"] >= 0.0


def test_ledoit_wolf_exactness_and_psd():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(8, 4, 32, seed=61)
    mu, sig_lw, alpha = fit_ledoit_wolf_cov_f64(b0, device=dev, chunk_size=19)
    assert 0.0 <= alpha <= 1.0
    assert torch.allclose(sig_lw, sig_lw.T, atol=1e-12)
    evals = torch.linalg.eigvalsh(sig_lw)
    assert float(evals.min().item()) > 0.0

    # Independent dense reference check
    x = b0.reshape(-1, 32).double()
    n, d = x.shape
    mu_ref = x.mean(dim=0)
    z = x - mu_ref
    s_ref = (z.T @ z) / float(n)
    mu_bar = torch.trace(s_ref) / float(d)
    delta2 = ((s_ref - mu_bar * torch.eye(d, dtype=torch.float64)) ** 2).sum()
    beta2 = sum(((torch.outer(z[i], z[i]) - s_ref) ** 2).sum() for i in range(n)) / float(n * n)
    alpha_ref = float(min(1.0, max(0.0, (beta2 / delta2).item())))
    sig_ref = (1.0 - alpha_ref) * s_ref + alpha_ref * mu_bar * torch.eye(d, dtype=torch.float64)
    assert abs(alpha - alpha_ref) < 1e-10
    assert torch.allclose(mu, mu_ref, atol=1e-10)
    assert torch.allclose(sig_lw, sig_ref, atol=1e-10)


def test_a1_a2_a3_gaussian_floor_ceiling_and_exact_mahalanobis():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(12, 4, 32, seed=71)
    b1 = _synthetic_tokens(12, 4, 32, seed=72)
    t0 = _synthetic_tokens(2, 4, 32, seed=73)
    t1 = _synthetic_tokens(2, 4, 32, seed=74)
    sps = [fit_pca_spectrum(b0, device=dev), fit_pca_spectrum(b1, device=dev)]
    lw0 = fit_ledoit_wolf_cov_f64(b0, device=dev)
    lw1 = fit_ledoit_wolf_cov_f64(b1, device=dev)
    mus = [lw0[0], lw1[0]]
    sigs = [lw0[1], lw1[1]]

    # A1: Mean-only exact ||x - mu||_2^2 check (blur_sigma=0)
    enc_m0 = encode_mean_only_bank(sps)
    assert enc_m0["feasible"] is True
    sc_m0, mp_m0 = score_mean_only_bank([t0, t1], enc_m0["payload"], dev, blur_sigma=0.0)
    assert sc_m0.shape == (2,) and mp_m0.shape == (2, 224, 224)
    assert float(mp_m0.min().item()) >= 0.0 and torch.isfinite(mp_m0).all()

    # A2: Diag-LW
    enc_dg = encode_diag_lw_bank(mus, sigs)
    assert enc_dg["feasible"] is True and enc_dg["raw_bytes"] > enc_m0["raw_bytes"]
    sc_dg, mp_dg = score_diag_lw_bank([t0, t1], enc_dg["payload"], dev)
    assert float(mp_dg.min().item()) >= 0.0 and torch.isfinite(sc_dg).all()

    # A3: Full Cholesky-FP16 Mahalanobis must stay non-negative and close to FP64 exact
    enc_mh = encode_full_mahalanobis_lw_bank(mus, sigs)
    assert enc_mh["feasible"] is True
    sc_mh, mp_mh = score_full_mahalanobis_lw_bank([t0, t1], enc_mh["payload"], dev, out_size=(4, 4), blur_sigma=0.0)
    assert float(mp_mh.min().item()) >= 0.0 and torch.isfinite(sc_mh).all()
    # Direct FP64 reference on scale 0 + scale 1 with weights (0.4, 0.6)
    ref_map = None
    for tok, mu, sig, w in ((t0, mus[0], sigs[0], 0.4), (t1, mus[1], sigs[1], 0.6)):
        dim = tok.shape[-1]
        jitter = 1e-5 * max(float(torch.trace(sig).item()) / float(dim), 1.0)
        sig_inv = torch.linalg.inv(sig + jitter * torch.eye(dim, dtype=torch.float64))
        z = tok.reshape(-1, dim).double() - mu
        d2 = (z * (z @ sig_inv)).sum(dim=-1).reshape(2, 4, 4).float()
        ref_map = (w * d2) if ref_map is None else (ref_map + w * d2)
    rel_err = float((mp_mh - ref_map).abs().mean().item() / max(float(ref_map.abs().mean().item()), 1e-6))
    assert rel_err < 0.05, f"Cholesky-FP16 Mahalanobis drift too large: {rel_err}"


def test_a4_weighted_minor_lw_and_a5_top_int4_strict_budget():
    dev = torch.device("cpu")
    b0 = _synthetic_tokens(10, 4, 48, seed=81)
    b1 = _synthetic_tokens(10, 4, 48, seed=82)
    t0 = _synthetic_tokens(2, 4, 48, seed=83)
    t1 = _synthetic_tokens(2, 4, 48, seed=84)
    sps = [fit_pca_spectrum(b0, device=dev), fit_pca_spectrum(b1, device=dev)]
    covs = [compute_build_cov_f64(b0, device=dev)[1], compute_build_cov_f64(b1, device=dev)[1]]
    lw_sigs = [fit_ledoit_wolf_cov_f64(b0, device=dev)[1], fit_ledoit_wolf_cov_f64(b1, device=dev)[1]]

    # A4 strict byte budget check (including +2*m FP16 weights)
    cap = 2048
    enc_s2 = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap - 128, solver="gptq")
    wm_meta, sc_wm, mp_wm = encode_and_score_weighted_minor_lw(
        enc_s2["payload"], lw_sigs, [t0, t1], dev, budget_bytes=cap
    )
    assert wm_meta["extra_weight_bytes"] == 2 * sum(enc_s2["cols_per_scale"])
    assert wm_meta["raw_bytes"] == len(enc_s2["payload"]) + wm_meta["extra_weight_bytes"]
    assert wm_meta["feasible"] is True and wm_meta["raw_bytes"] <= cap
    assert torch.isfinite(sc_wm).all() and float(mp_wm.min().item()) >= 0.0

    # A5 fair top-side 4-bit (RTN, S1 MSE-clip, S2 GPTQ) strict byte cap + mtop1p_frac control
    for kw in (
        dict(side_mode="top", transform="left_dct", solver="rtn"),
        dict(side_mode="top", transform="left_dct", solver="rtn", use_s1_clip=True),
        dict(side_mode="top", transform="left_dct", solver="gptq"),
    ):
        enc_t = encode_stage8_subspace_bank(sps, covs, budget_bytes=cap, **kw)
        assert enc_t["feasible"] is True and enc_t["raw_bytes"] <= cap
        assert enc_t["sides_per_scale"] == ["top", "top"]
        ld_t = load_class_bank(enc_t["payload"], dev)
        sc_05, _ = score_multiscale_with_controls([t0, t1], ld_t, dev, mtop1p_frac=0.005)
        sc_20, mp_20 = score_multiscale_with_controls([t0, t1], ld_t, dev, mtop1p_frac=0.02)
        assert torch.isfinite(sc_05).all() and torch.isfinite(sc_20).all() and torch.isfinite(mp_20).all()
        # Smaller top-k fraction averages higher tail values -> score(0.5%) >= score(2.0%)
        assert bool((sc_05 >= sc_20 - 1e-5).all())


def test_stratified_class_level_inference_bca_signflip_wtl():
    # Equal-dataset weights (0.5, 0.5) despite unequal stratum sizes (15 vs 12)
    mv_pos = {f"m{i}": 2.0 + 0.1 * i for i in range(15)}
    vi_pos = {f"v{i}": 4.0 + 0.1 * i for i in range(12)}
    res = stratified_class_level_inference(
        {"mvtec_ad": mv_pos, "visa": vi_pos},
        stratum_weights={"mvtec_ad": 0.5, "visa": 0.5},
        n_resamples=2000,
        tie_margin_pp=0.50,
        seed=20308,
    )
    expected_obs = 0.5 * float(np.mean(list(mv_pos.values()))) + 0.5 * float(np.mean(list(vi_pos.values())))
    assert abs(res["obs_weighted_mean_pp"] - expected_obs) < 1e-12
    assert res["wins_gt_margin"] == 27 and res["ties_within_margin"] == 0 and res["losses_lt_neg_margin"] == 0
    assert res["bca_ci95_low_pp"] > 0.5 and res["percentile_ci95_low_pp"] > 0.5
    assert res["signflip_p_two_sided"] < 0.005
    assert res["loco_min_pp"] <= res["obs_weighted_mean_pp"] <= res["loco_max_pp"]

    # Zero-centered symmetric deltas -> non-significant sign-flip p-value
    mv_zero = {f"m{i}": (-1.0 if i % 2 == 0 else 1.0) * (0.2 * (i // 2 + 1)) for i in range(14)}
    vi_zero = {f"v{i}": (-1.0 if i % 2 == 0 else 1.0) * (0.2 * (i // 2 + 1)) for i in range(12)}
    res0 = stratified_class_level_inference(
        {"mvtec_ad": mv_zero, "visa": vi_zero},
        stratum_weights={"mvtec_ad": 0.5, "visa": 0.5},
        n_resamples=2000,
        tie_margin_pp=0.50,
        seed=20309,
    )
    assert abs(res0["obs_weighted_mean_pp"]) < 1e-12
    assert res0["signflip_p_two_sided"] > 0.5
    assert res0["bca_ci95_low_pp"] < 0.0 < res0["bca_ci95_high_pp"]


def test_kolektorsdd2_loader_ignores_official_zip_duplicate_copies(tmp_path: Path):
    from PIL import Image

    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    train_dir.mkdir()
    test_dir.mkdir()

    rgb = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    mask_ok = Image.fromarray(np.zeros((16, 16), dtype=np.uint8))
    mask_bad = Image.fromarray(np.full((16, 16), 255, dtype=np.uint8))

    # Canonical train samples + official zip duplicate copy artifacts
    rgb.save(train_dir / "10301.png")
    mask_ok.save(train_dir / "10301_GT.png")
    rgb.save(train_dir / "10301 (copy).png")
    mask_ok.save(train_dir / "10301_GT (copy).png")
    rgb.save(train_dir / "10302.png")
    mask_bad.save(train_dir / "10302_GT.png")

    # Canonical test samples (1 normal, 1 anomalous)
    rgb.save(test_dir / "20001.png")
    mask_ok.save(test_dir / "20001_GT.png")
    rgb.save(test_dir / "20002.png")
    mask_bad.save(test_dir / "20002_GT.png")

    sp = load_kolektorsdd2_split(tmp_path, max_build=128, seed=20308, out_size=(16, 16))
    assert [p.name for p in sp["build_paths"]] == ["10301.png"]
    assert [p.name for p in sp["test_paths"]] == ["20001.png", "20002.png"]
    assert sp["test_labels"].tolist() == [0, 1]
    assert sp["test_masks"].shape == (2, 16, 16)
    assert not sp["test_masks"][0].any() and sp["test_masks"][1].all()


def test_stage4_locked_core_12_files_untouched():
    lock_p = Path(__file__).resolve().parents[1] / "results" / "stage4_lock_manifest.json"
    if not lock_p.is_file():
        return
    res = verify_stage4_core_hashes(lock_p)
    assert res["all_matched"] is True
    assert res["n_core_files_verified"] == 12
