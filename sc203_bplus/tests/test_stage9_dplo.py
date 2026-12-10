"""Unit & mathematical verification tests for Stage 9 (S3 / DPLO) on CPU."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from sc203_bplus.runners.stage7_v3_optim import (
    compute_build_cov_f64,
    verify_stage4_core_hashes,
)
from sc203_bplus.runners.stage9_dplo_suite import (
    _evaluate_encoded_bank_full,
    _evaluate_stage9d_gates,
    _fit_two_scale_spectra_and_moments,
    run_stage9a_verify,
)
from sc203_bplus.stage8_mechanisms import _build_hessian_in_transform_space
from sc203_bplus.stage9_dplo import (
    DPLOConfig,
    audit_dplo_decoder_parity,
    build_effective_symmetric_matrix,
    compute_continuous_gradient,
    compute_exact_gram_objective,
    compute_exact_qr_objective,
    compute_scaled_conditioning,
    compute_second_moment_fp16_parallel_axis,
    compute_subspace_geometry_metrics,
    compute_unit_norm_scales_fp16,
    encode_stage9_dplo_bank,
    quantize_projected_s2_columns,
    refine_int4_cd_surrogate,
    refine_int4_dplo,
    unpack_signed_int4_codes,
)
from sc203_bplus.subspace_codec import (
    dct2_matrix,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)


def _make_spd_matrix(dim: int, seed: int, with_ties: bool = True) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    q, _ = torch.linalg.qr(torch.as_tensor(rng.standard_normal((dim, dim)), dtype=torch.float64))
    evals = torch.logspace(-3, 2, dim, dtype=torch.float64)
    if with_ties and dim >= 6:
        evals[1] = evals[0]
        evals[-2] = evals[-1]
    h = q @ torch.diag(evals) @ q.T
    return 0.5 * (h + h.T)


def test_qr_gram_scale_and_right_rotation_identities() -> None:
    rng = np.random.default_rng(101)
    for dim in (8, 16, 24):
        h0 = _make_spd_matrix(dim, seed=dim + 7)
        for m in (1, 2, 4):
            k = torch.as_tensor(rng.integers(-7, 8, size=(dim, m)), dtype=torch.int16)
            while compute_scaled_conditioning(k, np.ones(m, dtype=np.float16))[2] < m:
                k = torch.as_tensor(rng.integers(-7, 8, size=(dim, m)), dtype=torch.int16)
            j_qr = compute_exact_qr_objective(k, h0)
            j_gram = compute_exact_gram_objective(k, h0)
            assert abs(j_qr - j_gram) < 1e-10

            scales = torch.as_tensor(rng.uniform(0.1, 4.0, size=(m,)), dtype=torch.float64)
            j_scaled = compute_exact_qr_objective(k.to(torch.float64) * scales[None, :], h0)
            assert abs(j_qr - j_scaled) < 1e-10

            r_orth, _ = torch.linalg.qr(torch.as_tensor(rng.standard_normal((m, m)), dtype=torch.float64))
            j_rot = compute_exact_qr_objective(k.to(torch.float64) @ r_orth, h0)
            assert abs(j_qr - j_rot) < 1e-10


def test_continuous_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(202)
    dim, m = 14, 3
    h0 = _make_spd_matrix(dim, seed=202)
    k = torch.as_tensor(rng.standard_normal((dim, m)), dtype=torch.float64)
    grad = compute_continuous_gradient(k, h0)
    eps = 1e-6
    fd = torch.zeros_like(k)
    for i in range(dim):
        for j in range(m):
            kp = k.clone()
            km = k.clone()
            kp[i, j] += eps
            km[i, j] -= eps
            fd[i, j] = (compute_exact_qr_objective(kp, h0) - compute_exact_qr_objective(km, h0)) / (2.0 * eps)
    rel_err = float((grad - fd).abs().max().item()) / max(float(fd.abs().max().item()), 1e-12)
    assert rel_err < 1e-6


@pytest.mark.parametrize("step_mode", ["pm1", "full_alphabet"])
@pytest.mark.parametrize("dim,m", [(10, 1), (16, 4), (20, 5)])
def test_naive_lowrank_and_rank1_solvers_agree_exactly(step_mode: str, dim: int, m: int) -> None:
    rng = np.random.default_rng(300 + dim * 10 + m)
    h0 = _make_spd_matrix(dim, seed=400 + dim + m)
    k0 = torch.as_tensor(rng.integers(-7, 8, size=(dim, m)), dtype=torch.int16)
    sc = np.full((m,), 0.25, dtype=np.float16)
    common = dict(
        step_mode=step_mode,
        cand_mode="full",
        col_order="natural",
        max_sweeps=2,
        min_sigma=0.0,
        scale_policy="frozen_s2",
        refresh_every=2,
        tol=1e-11,
    )
    r_naive = refine_int4_dplo(k0, sc, h0, DPLOConfig(solver_mode="naive", **common))
    r_low = refine_int4_dplo(k0, sc, h0, DPLOConfig(solver_mode="fast_lowrank", **common))
    r_r1 = refine_int4_dplo(k0, sc, h0, DPLOConfig(solver_mode="fast_rank1", **common))

    assert r_naive.final_objective <= r_naive.initial_objective + 1e-12
    assert torch.equal(r_naive.codes, r_low.codes)
    assert torch.equal(r_naive.codes, r_r1.codes)
    assert abs(r_naive.final_objective - r_low.final_objective) < 1e-10
    assert abs(r_naive.final_objective - r_r1.final_objective) < 1e-10
    assert r_r1.max_cache_drift < 1e-8


def test_full_alphabet_matches_or_beats_pm1_in_one_sweep() -> None:
    # 2D toy example from proposal Section 3.4: M=diag(100, 1), K=[2, 7]^T -> full_alphabet jumps 2 -> 0 in 1 sweep!
    h0 = torch.diag(torch.tensor([100.0, 1.0], dtype=torch.float64))
    k0 = torch.tensor([[2], [7]], dtype=torch.int16)
    sc = np.array([0.15], dtype=np.float16)

    r_pm1 = refine_int4_dplo(k0, sc, h0, DPLOConfig(solver_mode="fast_rank1", step_mode="pm1", max_sweeps=1, min_sigma=0.0))
    r_full = refine_int4_dplo(k0, sc, h0, DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=1, min_sigma=0.0))

    assert int(r_pm1.codes[0, 0].item()) == 1
    assert abs(r_pm1.final_objective - (100.0 + 49.0) / 50.0) < 1e-10
    assert int(r_full.codes[0, 0].item()) == 0
    assert abs(r_full.final_objective - 1.0) < 1e-10
    assert r_full.final_objective < r_pm1.final_objective


def test_conditioning_gate_and_unit_norm_scale_renorm() -> None:
    rng = np.random.default_rng(505)
    dim, m = 16, 4
    h0 = _make_spd_matrix(dim, seed=505)
    # Build well-conditioned initial codes with scales giving sigma_min > 0.6
    q_init, _ = torch.linalg.qr(torch.as_tensor(rng.standard_normal((dim, m)), dtype=torch.float64))
    sc_f = (q_init.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
    k0 = torch.round(q_init / sc_f.float().to(torch.float64)[None, :]).clamp(-7, 7).to(torch.int16)
    sc_np = sc_f.numpy()

    s_init, _, _ = compute_scaled_conditioning(k0, sc_np)
    assert s_init >= 0.50

    res = refine_int4_dplo(
        k0, sc_np, h0,
        DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50, scale_policy="frozen_s2"),
    )
    assert res.sigma_min_final >= 0.50 - 1e-9
    assert res.final_objective <= res.initial_objective + 1e-9

    # Zero-byte unit-norm scale renormalization yields unit column norms (within FP16 precision)
    sc_unit = compute_unit_norm_scales_fp16(res.codes)
    col_norms = torch.sqrt((res.codes.to(torch.float64) * torch.as_tensor(sc_unit.astype(np.float32), dtype=torch.float64)[None, :]).square().sum(dim=0))
    assert float((col_norms - 1.0).abs().max().item()) < 5e-3


def test_parallel_axis_second_moment_fp16_exact() -> None:
    rng = np.random.default_rng(606)
    x = torch.as_tensor(rng.standard_normal((96, 24)) * 3.0 - 0.7, dtype=torch.float32)
    mu64, cov64 = compute_build_cov_f64(x)
    mu16 = mu64.float().numpy().astype(np.float16)
    m_pa = compute_second_moment_fp16_parallel_axis(cov64, mu64, mu16, x.shape[0])
    z = x.to(torch.float64) - torch.as_tensor(mu16.astype(np.float32), dtype=torch.float64)[None, :]
    m_direct = (z.T @ z) / float(x.shape[0])
    assert float((m_pa - m_direct).abs().max().item()) < 1e-12


def test_cd_surrogate_and_projected_s2_and_axis_d() -> None:
    rng = np.random.default_rng(707)
    dim, m = 24, 4
    cov = _make_spd_matrix(dim, seed=707)
    _, evecs = torch.linalg.eigh(cov)
    u_minor = evecs[:, :m].float()
    c_d = dct2_matrix(dim, dtype=torch.float64)
    v_rot = c_d @ u_minor.to(torch.float64)
    h0 = 0.5 * (c_d @ cov @ c_d.T + (c_d @ cov @ c_d.T).T)
    h_gptq = _build_hessian_in_transform_space(cov, transform="left_dct", gamma=0.01, hessian_mode="full", offdiag_lambda=1.0)

    # Projected-S2 packs valid INT4 codes
    p_proj, s_proj, d_proj = quantize_projected_s2_columns(u_minor, cov)
    k_proj = unpack_signed_int4_codes(p_proj, dim)
    assert k_proj.shape == (dim, m)
    assert int(k_proj.min().item()) >= -7 and int(k_proj.max().item()) <= 7
    assert d_proj["solver"] == "projected_s2"

    # CD-Surrogate monotonically reduces surrogate objective
    r_cd = refine_int4_cd_surrogate(
        k_proj, s_proj, v_rot, h_gptq, h0,
        DPLOConfig(step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50),
    )
    assert r_cd.final_objective <= r_cd.initial_objective + 1e-9

    # Axis-D projector-preserving effective matrix (indefinite symmetric) works seamlessly in fast_rank1
    h_eff, c_m = build_effective_symmetric_matrix(h0, u_rot_ref=v_rot, alpha_projector=0.5)
    assert c_m > 0.0
    assert float((h_eff - h_eff.T).abs().max().item()) < 1e-12
    r_d = refine_int4_dplo(
        k_proj, s_proj, h0,
        DPLOConfig(solver_mode="fast_rank1", step_mode="full_alphabet", max_sweeps=2, min_sigma=0.50, alpha_projector=0.5),
        u_rot_ref=v_rot,
    )
    assert r_d.final_objective <= r_d.initial_objective + 1e-9


def test_sc3b_bank_zero_byte_diff_decoder_parity_and_determinism() -> None:
    rng = np.random.default_rng(808)
    dim = 64
    build_toks = [
        torch.as_tensor(rng.standard_normal((48, 4, dim)), dtype=torch.float32),
        torch.as_tensor(rng.standard_normal((48, 4, dim)), dtype=torch.float32),
    ]
    test_toks = [
        torch.as_tensor(rng.standard_normal((6, 4, dim)), dtype=torch.float32),
        torch.as_tensor(rng.standard_normal((6, 4, dim)), dtype=torch.float32),
    ]
    spectra = [fit_pca_spectrum(t) for t in build_toks]
    mus, covs = zip(*(compute_build_cov_f64(t) for t in build_toks))

    enc_s2 = encode_stage9_dplo_bank(
        spectra, list(covs), budget_bytes=4096, side_mode="minor", init_mode="s2", refine_mode="none", mus_f64=list(mus)
    )
    cfg = DPLOConfig(
        solver_mode="fast_rank1", step_mode="full_alphabet", cand_mode="grad_topk",
        candidate_fraction=0.25, max_sweeps=2, min_sigma=0.50, moment_mode="second_moment_fp16",
    )
    enc_s3_1 = encode_stage9_dplo_bank(
        spectra, list(covs), budget_bytes=4096, side_mode="minor", init_mode="s2", refine_mode="dplo", dplo_cfg=cfg, mus_f64=list(mus)
    )
    enc_s3_2 = encode_stage9_dplo_bank(
        spectra, list(covs), budget_bytes=4096, side_mode="minor", init_mode="s2", refine_mode="dplo", dplo_cfg=cfg, mus_f64=list(mus)
    )

    assert enc_s3_1["feasible"]
    assert enc_s3_1["raw_bytes"] == enc_s2["raw_bytes"]
    assert enc_s3_1["cols_per_scale"] == enc_s2["cols_per_scale"]
    assert enc_s3_1["payload_sha256"] == enc_s3_2["payload_sha256"]
    assert enc_s3_1["decoder_audit"]["max_rel_diff"] < 1e-3
    assert enc_s3_1["decoder_audit"]["max_qr_ortho_err"] < 1e-4

    # Loads cleanly through untouched SC3B decoder & produces finite maps
    bank = load_class_bank(enc_s3_1["payload"], device=torch.device("cpu"))
    scores, maps = score_multiscale_bank(test_toks, bank, device=torch.device("cpu"))
    assert torch.isfinite(maps).all() and torch.isfinite(scores).all()

    # Exercise full runner evaluation pipeline (_evaluate_encoded_bank_full + ExtendedLocalization + M3 audit)
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    masks = np.zeros((6, 224, 224), dtype=bool)
    masks[3:, 80:120, 80:120] = True
    sp_m, _, _, m_b, m_t = _fit_two_scale_spectra_and_moments(build_toks, test_toks, labels, torch.device("cpu"))
    row, maps_np = _evaluate_encoded_bank_full(
        enc=enc_s3_1, spectra=sp_m, test_tokens=test_toks,
        m_build_list=m_b, m_test_list=m_t,
        masks=masks, labels=labels, valid_loc=np.ones(6, dtype=bool),
        device=torch.device("cpu"), dataset="mvtec_ad", category="synth",
        group="unit", arm="S3_DPLO", budget="4k", s2_ref_bytes=enc_s2["raw_bytes"],
    )
    assert row["byte_diff_vs_s2"] == 0
    assert row["m3_bound_holds_all"] == 1
    assert math.isfinite(row["aupro_05_pct"])
    assert maps_np.shape == (6, 224, 224)

    # Subspace geometry helper sanity
    geom = compute_subspace_geometry_metrics(enc_s3_1["true_bases"][0], bank["heads"][0]["Q"])
    assert 0.0 <= geom["max_principal_angle_deg"] <= 90.0
    assert geom["projector_frob_dist"] >= 0.0


def test_stage9a_runner_and_stage9d_gate_logic(tmp_path: Path) -> None:
    rep = run_stage9a_verify(tmp_path / "s9a")
    assert rep["all_passed"] is True
    assert (tmp_path / "s9a" / "stage9a_verify_report.json").is_file()
    assert (tmp_path / "s9a" / "stage9a_d768_timing_bench.csv").is_file()

    # Verify Stage 9D gate classification (GO vs MECHANISM_ONLY)
    mock_rows = [
        {
            "dataset": "mvtec_ad", "category": "bottle", "arm": "S3_DPLO_locked", "budget": "16k",
            "feasible": 1, "byte_diff_vs_s2": 0, "m3_bound_holds_all": 1, "decoder_obj_rel_diff_max": 1e-5,
            "aupro_05_pct": 80.0, "sigma_min_pre_qr_min": 0.85, "fallback_count": 0,
            "build_tr_delta_mean": 0.05, "test_normal_delta_mean": 0.06, "encoding_ms": 500.0,
        },
        {
            "dataset": "mvtec_ad", "category": "bottle", "arm": "S2_gptq_int4", "budget": "16k",
            "feasible": 1, "byte_diff_vs_s2": 0, "m3_bound_holds_all": 1, "decoder_obj_rel_diff_max": 1e-5,
            "aupro_05_pct": 79.0, "sigma_min_pre_qr_min": 0.85, "fallback_count": 0,
            "build_tr_delta_mean": 0.12, "test_normal_delta_mean": 0.13, "encoding_ms": 50.0,
        },
    ]
    boot_go = [
        {"contrast": "PRIMARY_16k_S3_vs_S2", "dev_equal_macro_mean_pp": 0.90, "ci95_low_pp": 0.60},
        {"contrast": "GUARD_64k_S3_vs_S2", "dev_equal_macro_mean_pp": 0.02, "ci95_low_pp": -0.05},
    ]
    cls_go = [
        {"contrast": "PRIMARY_16k_S3_vs_S2", "metric": "aupro_05_pct", "sign_flip_p": 0.002},
        {"contrast": "PRIMARY_16k_S3_vs_S2", "metric": "small_aupro_05_pct", "bca_ci_low_pp": 0.10},
        {"contrast": "PRIMARY_16k_S3_vs_S2", "metric": "pixel_ap_pct", "bca_ci_low_pp": 0.05},
    ]
    v_go = _evaluate_stage9d_gates(
        dev_rows=mock_rows, boot_results=boot_go, class_stats=cls_go, primary_budget="16k", min_sigma_gate=0.50
    )
    assert v_go["verdict"] == "GO"

    boot_mech = [
        {"contrast": "PRIMARY_16k_S3_vs_S2", "dev_equal_macro_mean_pp": 0.05, "ci95_low_pp": -0.10},
        {"contrast": "GUARD_64k_S3_vs_S2", "dev_equal_macro_mean_pp": 0.01, "ci95_low_pp": -0.05},
    ]
    v_mech = _evaluate_stage9d_gates(
        dev_rows=mock_rows, boot_results=boot_mech, class_stats=cls_go, primary_budget="16k", min_sigma_gate=0.50
    )
    assert v_mech["verdict"] == "MECHANISM_ONLY"


def test_stage4_locked_core_hashes_remain_unmodified() -> None:
    env_lock = os.environ.get("SC203_STAGE4_LOCK_MANIFEST")
    lock_manifest = Path(env_lock) if env_lock else (Path(__file__).resolve().parent.parent / "results" / "stage4_lock_manifest.json")
    if not lock_manifest.is_file():
        return
    res = verify_stage4_core_hashes(lock_manifest)
    assert res["all_matched"] is True
    assert res["n_core_files_verified"] == 12
