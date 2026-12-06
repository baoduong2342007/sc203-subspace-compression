"""Comprehensive unit tests for Stage 6 (`stage6_v3_geometry_ablation.py`).

Verifies:
1. Algebraic identity: left-only inverse == full 2D inverse under BOTH `use_qr=True` and `use_qr=False`.
2. Exact 3-term signed spectral leakage identity (with Bessel (n-1)/n scaling) at BOTH full-rank and truncated-rank,
   plus exact empirical test-normal second-moment trace and covariance-shift decomposition.
3. Exact byte & pixel-map parity between Stage 6 (`int4_dct_2d`, `int4_raw`, `int8`) and locked `subspace_codec.py`.
4. Deterministic Mezzadri Haar orthogonal matrix orthonormality and reproducibility.
5. `spectral_optimal` and `fusion_40_60` cross-scale allocators: strict raw-byte feasibility, objective optimality
   vs `equal_50_50`, and deterministic tie-breaking.
6. Defect-interior 3x3 erosion and tiny-defect fallback.
7. Pre-quantization peak-to-L2 reduction of 2D-DCT on spiky eigenvector columns and cancellation-free angle spectrum.
"""

from __future__ import annotations

import numpy as np
import torch

from sc203_bplus.runners.stage6_v3_geometry_ablation import (
    HAAR_SEED,
    allocate_spectral_optimal_caps,
    allocate_weighted_caps,
    basis_peak_to_l2,
    build_defect_interior_masks,
    compute_second_moment_about_mu,
    compute_signed_spectral_leakage,
    encode_decode_rotation_basis,
    exact_serialized_bytes_for_caps,
    haar_orthogonal_matrix,
    heldout_pixel_shift_diagnostics,
    principal_angle_spectrum,
    score_heads_multiscale,
    selected_column_indices,
    verify_left_vs_full_inverse_identity,
)
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
    score_single_scale_tokens,
    select_basis,
)


def _synthetic_multiscale_tokens(
    dim: int = 64,
    n_build: int = 8,
    n_test: int = 6,
    p0: int = 16,
    p1: int = 64,
    seed: int = 123,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate realistic flat-spectrum tokens where k_top(0.99) > dim/2 (so adaptive selects minor)."""
    g = torch.Generator().manual_seed(seed)
    # Power-law decay with moderate tail so k_top ~ 0.75 * dim
    scales = torch.linspace(2.5, 0.35, dim)
    b0 = torch.randn(n_build, p0, dim, generator=g) * scales + 0.5
    b1 = torch.randn(n_build, p1, dim, generator=g) * (scales * 1.1) - 0.3
    t0 = torch.randn(n_test, p0, dim, generator=g) * scales + 0.5
    t1 = torch.randn(n_test, p1, dim, generator=g) * (scales * 1.1) - 0.3
    # Inject synthetic anomaly in last 2 test images
    t0[-2:, 0:3, -10:] += 4.0
    t1[-2:, 0:8, -10:] += 4.0
    return [b0, b1], [t0, t1]


def test_left_only_vs_full_2d_inverse_identity_qr_on_and_off() -> None:
    device = torch.device("cpu")
    b_toks, t_toks = _synthetic_multiscale_tokens(dim=64)
    sp = fit_pca_spectrum(b_toks[0], device=device, ev_threshold=0.99)
    _, u_true, _ = select_basis(sp, "adaptive", max_cols=None, minor_strategy="contiguous")
    assert u_true.shape[1] > 0

    audit = verify_left_vs_full_inverse_identity(u_true, sp.mu, t_toks[0], device)
    assert audit["qr_on"]["max_rel_score_diff"] < 1e-4
    assert audit["qr_off"]["max_rel_score_diff"] < 1e-4
    assert audit["qr_on"]["rank_left"] == audit["qr_on"]["rank_full"]
    assert audit["qr_off"]["rank_left"] == audit["qr_off"]["rank_full"]


def test_exact_3term_signed_spectral_leakage_identity_full_and_truncated() -> None:
    device = torch.device("cpu")
    b_toks, t_toks = _synthetic_multiscale_tokens(dim=64, n_build=10, n_test=6)
    sp = fit_pca_spectrum(b_toks[0], device=device, ev_threshold=0.99)
    assert sp.adaptive_side == "minor" and sp.k_minor >= 8

    m_build = compute_second_moment_about_mu(b_toks[0], sp.mu, device)
    m_test = compute_second_moment_about_mu(t_toks[0][:4], sp.mu, device)

    for max_cols in (None, max(3, sp.k_minor // 2)):
        side, idx, _ = selected_column_indices(sp, "adaptive", max_cols=max_cols, minor_strategy="contiguous")
        assert side == "minor"
        u_s = sp.evecs[:, idx].contiguous()
        dec = encode_decode_rotation_basis(u_s, sp.mu, "int4_raw", device, use_qr=True)

        lk = compute_signed_spectral_leakage(sp, idx, dec["Q"], m_build, m_test, device)
        # 1) Exact algebraic identity on build: 3-term sum == tr(H M_build)
        assert lk["build_identity_residual"] < 1e-5
        # 2) Non-negative leakage terms, non-positive loss term
        assert lk["build_top_leakage"] >= -1e-10
        assert lk["build_omitted_minor_leakage"] >= -1e-10
        assert lk["build_retained_minor_loss"] <= 1e-10
        if max_cols is None:
            assert abs(lk["build_omitted_minor_leakage"]) < 1e-10
        else:
            assert lk["build_omitted_minor_leakage"] > 0.0

        # 3) Exact equality against direct patch-by-patch mean(e_Q - e_S) on build & test normal (using exact sp.mu)
        h_q = {"mu": sp.mu, "Q": dec["Q"], "side": "minor", "dim": sp.dim, "m": len(idx)}
        h_s = {"mu": sp.mu, "Q": u_s, "side": "minor", "dim": sp.dim, "m": len(idx)}
        emp_build = float((score_single_scale_tokens(b_toks[0], h_q, device) - score_single_scale_tokens(b_toks[0], h_s, device)).double().mean().item())
        emp_test = float((score_single_scale_tokens(t_toks[0][:4], h_q, device) - score_single_scale_tokens(t_toks[0][:4], h_s, device)).double().mean().item())
        assert abs(emp_build - lk["build_pred_delta"]) < 1e-4
        assert abs(emp_test - lk["test_normal_mean_delta"]) < 1e-4
        assert abs((lk["test_normal_mean_delta"] - lk["build_pred_delta"]) - lk["cov_shift_term"]) < 1e-6


def test_stage6_exact_parity_with_subspace_codec() -> None:
    device = torch.device("cpu")
    b_toks, t_toks = _synthetic_multiscale_tokens(dim=64)
    spectra = [fit_pca_spectrum(b_toks[0], device=device), fit_pca_spectrum(b_toks[1], device=device)]

    for codec, rot_mode in (("int4_dct", "int4_dct_2d"), ("int4_raw", "int4_raw"), ("int8", "int8")):
        for b_bytes in (None, 2 * 1024):
            cfg = SubspaceCodecConfig(side_mode="adaptive", codec=codec, budget_bytes=b_bytes, allocation_mode="equal")
            enc = encode_class_bank(spectra, cfg)
            ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
            sc_ref, mp_ref = score_multiscale_bank(t_toks, ld, device)

            caps = enc["cols_per_scale"]
            heads = []
            for s in range(2):
                sd, ix, _ = selected_column_indices(spectra[s], "adaptive", max_cols=caps[s], minor_strategy="contiguous")
                dec = encode_decode_rotation_basis(spectra[s].evecs[:, ix].contiguous(), spectra[s].mu, rot_mode, device, use_qr=True)
                heads.append({"mu": dec["mu"], "Q": dec["Q"], "side": sd, "dim": spectra[s].dim, "m": caps[s]})
            sc_s6, mp_s6 = score_heads_multiscale(t_toks, heads, device)

            assert torch.allclose(mp_ref, mp_s6, atol=1e-5, rtol=1e-5)
            assert torch.allclose(sc_ref, sc_s6, atol=1e-5, rtol=1e-5)
            # Exact serialized byte check
            assert exact_serialized_bytes_for_caps(spectra, caps, codec=codec, alloc_label="equal") == enc["raw_bytes"]


def test_haar_orthogonal_determinism_and_orthonormality() -> None:
    o1 = haar_orthogonal_matrix(64, seed=HAAR_SEED, dtype=torch.float64)
    o2 = haar_orthogonal_matrix(64, seed=HAAR_SEED, dtype=torch.float64)
    assert torch.equal(o1, o2)
    gram_err = float(torch.linalg.norm(o1.T @ o1 - torch.eye(64, dtype=torch.float64), ord="fro").item())
    assert gram_err < 1e-12


def test_spectral_optimal_and_weighted_allocators_strict_budget_and_optimality() -> None:
    device = torch.device("cpu")
    b_toks, _ = _synthetic_multiscale_tokens(dim=64)
    spectra = [fit_pca_spectrum(b_toks[0], device=device), fit_pca_spectrum(b_toks[1], device=device)]

    budget = 1400  # tight cap forcing truncation on both scales
    enc_eq = encode_class_bank(
        spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int4_dct", budget_bytes=budget, allocation_mode="equal")
    )
    caps_4060, bytes_4060 = allocate_weighted_caps(spectra, budget, (0.4, 0.6), codec="int4_dct")
    spec_opt = allocate_spectral_optimal_caps(spectra, budget, codec="int4_dct")
    spec_opt_2 = allocate_spectral_optimal_caps(spectra, budget, codec="int4_dct")

    assert bytes_4060 <= budget
    assert spec_opt["raw_bytes"] <= budget
    assert spec_opt["caps"] == spec_opt_2["caps"]  # deterministic tie-break

    # Compute exact objective for equal_50_50 and verify spectral_optimal <= equal_50_50
    def _eval_obj(caps: list[int]) -> float:
        obj = 0.0
        for s, w in enumerate((0.4, 0.6)):
            ev = spectra[s].evals.numpy().astype(np.float64)
            minor_all = np.arange(spectra[s].k_top, spectra[s].dim, dtype=np.int64)
            _, idx, _ = selected_column_indices(spectra[s], "minor", max_cols=caps[s], minor_strategy="contiguous")
            obj += w * max(0.0, float(ev[minor_all].sum()) - float(ev[idx].sum()))
        return obj

    assert spec_opt["objective_omitted_energy"] <= _eval_obj(enc_eq["cols_per_scale"]) + 1e-12
    assert spec_opt["objective_omitted_energy"] <= _eval_obj(caps_4060) + 1e-12


def test_defect_interior_erosion_and_tiny_defect_fallback() -> None:
    masks = np.zeros((3, 16, 16), dtype=bool)
    labels = np.array([0, 1, 1], dtype=np.int64)
    # Image 1: large 6x6 block -> 3x3 erosion leaves 4x4 = 16 interior pixels
    masks[1, 4:10, 4:10] = True
    # Image 2: tiny 1x2 defect -> erosion empties it -> fallback keeps 2 pixels
    masks[2, 7, 7:9] = True

    interior, n_def_valid, n_fallback = build_defect_interior_masks(masks, labels)
    assert n_def_valid == 2
    assert n_fallback == 1
    assert int(interior[0].sum()) == 0
    assert int(interior[1].sum()) == 16
    assert int(interior[2].sum()) == 2

    # Sanity check heldout_pixel_shift_diagnostics
    ref_map = np.ones((3, 16, 16), dtype=np.float32)
    q_map = ref_map.copy()
    q_map[0] += 0.25
    q_map[1, 5:9, 5:9] += 0.50
    q_map[2, 7, 7:9] += 0.50
    diag = heldout_pixel_shift_diagnostics(q_map, ref_map, labels, interior)
    assert abs(diag["normal_p99_shift"] - 0.25) < 1e-5
    assert abs(diag["defect_interior_med_shift"] - 0.50) < 1e-5
    assert abs(diag["paired_mae_normal"] - 0.25) < 1e-5
    assert abs(diag["paired_mae_defect"] - 0.50) < 1e-5


def test_2d_dct_reduces_spiky_basis_peak_to_l2_and_angle_error() -> None:
    device = torch.device("cpu")
    dim, m = 64, 16
    # 1) Canonical spiky basis: peak/L2 = 1.0 -> 2D-DCT reduces peak/L2 (theoretical ~2/pi on contiguous prefix)
    u_spiky = torch.eye(dim, m, dtype=torch.float32)
    mu = torch.zeros(dim, dtype=torch.float32)
    dec_raw = encode_decode_rotation_basis(u_spiky, mu, "int4_raw", device, use_qr=True)
    dec_2d = encode_decode_rotation_basis(u_spiky, mu, "int4_dct_2d", device, use_qr=True)
    assert dec_raw["peak_to_l2_max"] > 0.99
    assert dec_2d["peak_to_l2_max"] < 0.70
    assert dec_2d["peak_to_l2_mean"] < 0.55

    # 2) Heavy-tailed realistic orthonormal basis: 2D-DCT reduces both peak-to-L2 and RMS sin(theta) vs Raw-INT4
    g = torch.Generator().manual_seed(77)
    raw = torch.randn(dim, m, generator=g)
    # Inject sparse outliers per column before orthonormalization
    for j in range(m):
        raw[(j * 4) % dim, j] += 6.0
    u_heavy, _ = torch.linalg.qr(raw, mode="reduced")
    h_raw = encode_decode_rotation_basis(u_heavy, mu, "int4_raw", device, use_qr=True)
    h_2d = encode_decode_rotation_basis(u_heavy, mu, "int4_dct_2d", device, use_qr=True)
    assert h_2d["peak_to_l2_mean"] < h_raw["peak_to_l2_mean"]
    assert h_2d["angle"]["rms_sin"] < h_raw["angle"]["rms_sin"]

    ang = principal_angle_spectrum(u_heavy, h_2d["Q"])
    assert ang["sins"].shape == (m,)
    assert 0.0 <= ang["rms_sin"] <= ang["max_sin"] <= 1.0


def test_main_figure_export_smoke(tmp_path) -> None:
    from sc203_bplus.runners.stage6_v3_geometry_ablation import _generate_main_figure

    m1_rows = []
    m2_rows = []
    for ds, cat in (("mvtec_ad", "bottle"), ("visa", "candle")):
        for arm, rms, p99, dmed in (
            ("int4_raw", 0.32, 0.15, 0.08),
            ("int4_dct_left", 0.17, 0.05, 0.02),
            ("int4_dct_right", 0.25, 0.10, 0.05),
            ("int4_dct_2d", 0.14, 0.03, 0.01),
        ):
            m1_rows.append({
                "dataset": ds,
                "category": cat,
                "budget": "64k",
                "arm": arm,
                "rms_sin_mean": rms,
                "normal_p99_shift": p99,
                "defect_interior_med_shift": dmed,
            })
            m2_rows.append({
                "dataset": ds,
                "category": cat,
                "budget": "64k",
                "arm": arm,
                "build_top_leakage": rms * 10.0,
                "build_omitted_minor_leakage": rms * 1.5,
                "build_retained_minor_loss": -rms * 2.0,
                "test_normal_mean_delta": rms * 9.5,
            })
    _generate_main_figure(m1_rows, m2_rows, tmp_path)
    assert (tmp_path / "stage6_fig_v3_mechanism.png").is_file()
    assert (tmp_path / "stage6_fig_v3_mechanism.pdf").is_file()

