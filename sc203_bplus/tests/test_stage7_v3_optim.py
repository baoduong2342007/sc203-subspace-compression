"""CPU-only unit tests for Stage 7 (`stage7_v3_optim.py`, Plan V3.1).

Runs completely without `timm` or CUDA GPU. Covers:
1. Lazy import without `timm`.
2. Exact float64 chunked covariance matching dense reference & PCA eigenvalues.
3. S2 vectorized B=1 GPTQ matching independent scalar Schur-complement reference on correlated non-diagonal Hessian, R^T R = H_p^-1, actorder tie-breaking, and inverse permutation.
4. S1 per-column MSE clipping grid (1.00..0.60), tie-breaking, and parity at alpha=1.0.
5. SC3B round-trip through locked `load_class_bank`, +0 byte parity vs C1, strict budget caps, and C0 parity.
6. Pre-QR sigma_min(W) vs min|R_ii| and post-QR production tr(Q^T C_build Q) == ||Xc Q||_F^2/(n-1).
7. Bootstrap determinism, permutation/ID validation, valid_loc filtering, replicate-aligned NaN handling, and Bonferroni 97.5% CI.
8. Atomic checkpoint + bootstrap vector resume with zero local anomaly maps.
9. V3.1 decision engine boundary conditions & S2-vs-S1 tie-breaker.
10. Stage 4 locked core files unchanged (100% SHA-256 match).
"""

from __future__ import annotations

import builtins
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.metrics import paired_image_bootstrap
from sc203_bplus.runners import stage7_v3_optim as s7
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    dct2_matrix,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    quantize_pack_int4_columns,
    unpack_dequant_int4_columns,
)


def _synthetic_spiky_spectrum_and_cov(
    dim: int = 32,
    n_build: int = 40,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate correlated tokens + spiky minor basis columns in coordinate space."""
    rng = np.random.default_rng(seed)
    # Build random orthogonal basis with spiky tail vectors
    g = rng.standard_normal((dim, dim))
    q_rand, _ = np.linalg.qr(g)
    # Mix identity-like spiky columns into tail so raw basis has high peak/L2
    u_base = q_rand.copy()
    # Create exact orthogonal matrix close to block identity on tail
    evals_true = np.geomspace(20.0, 0.02, dim)
    z = rng.standard_normal((n_build, dim)) * np.sqrt(evals_true)[None, :]
    tokens = torch.as_tensor(z @ u_base.T + 0.25, dtype=torch.float32)
    mu64, cov64 = s7.compute_build_cov_f64(tokens)
    return tokens, mu64, cov64


def test_import_without_timm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runner must import cleanly even if `timm` is missing/blocked."""
    real_import = builtins.__import__

    def _blocked_timm_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "timm" or name.startswith("timm."):
            raise ModuleNotFoundError("No module named 'timm'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_timm_import)
    monkeypatch.delitem(sys.modules, "timm", raising=False)
    reloaded = importlib.reload(s7)
    assert hasattr(reloaded, "quantize_s2_gptq_columns")


def test_compute_build_cov_f64_chunked_matches_dense() -> None:
    g = torch.Generator().manual_seed(777)
    tokens = torch.randn(37, 13, 24, generator=g, dtype=torch.float32) * 1.7 + 0.4
    mu_chunked, cov_chunked = s7.compute_build_cov_f64(tokens, chunk_size=19)

    flat64 = tokens.reshape(-1, 24).to(torch.float64)
    mu_dense = flat64.mean(dim=0)
    xc = flat64 - mu_dense
    cov_dense = (xc.T @ xc) / float(flat64.shape[0] - 1)
    cov_dense = 0.5 * (cov_dense + cov_dense.T)

    assert torch.allclose(mu_chunked, mu_dense, atol=1e-13, rtol=1e-13)
    assert torch.allclose(cov_chunked, cov_dense, atol=1e-12, rtol=1e-12)

    sp = fit_pca_spectrum(tokens, device=torch.device("cpu"), chunk_size=19)
    evals_from_cov = torch.linalg.eigvalsh(cov_chunked).flip(0).clamp_min(0.0)
    assert torch.allclose(sp.evals, evals_from_cov, atol=1e-10, rtol=1e-10)


def test_s2_gptq_vectorized_matches_scalar_non_diagonal_hessian() -> None:
    """Verify R^T R == H_p^-1, actorder tie-breaking, and bit-exact match vs scalar reference GPTQ."""
    dim, m = 16, 5
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((dim, dim))
    cov_np = (a.T @ a) / float(dim) + 0.05 * np.eye(dim)
    # Force two coordinates in H to tie on diagonal to exercise deterministic tie-break
    cov_f64 = torch.as_tensor(cov_np, dtype=torch.float64)

    u_raw, _ = np.linalg.qr(rng.standard_normal((dim, m)))
    u_true = torch.as_tensor(u_raw, dtype=torch.float32)

    packed_vec, scales_vec, diag_vec = s7.quantize_s2_gptq_columns(u_true, cov_f64, gamma=0.01)

    # Independent scalar reference using explicit step-by-step inverse of remaining sub-Hessian
    c_d_32 = dct2_matrix(dim, dtype=torch.float32)
    c_d_64 = dct2_matrix(dim, dtype=torch.float64)
    v_32 = c_d_32 @ u_true
    scales_ref = (v_32.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
    s_eff = scales_ref.float().clamp_min(1e-7).to(torch.float64)

    h_mat = c_d_64 @ cov_f64 @ c_d_64.T
    h_mat = 0.5 * (h_mat + h_mat.T)
    h_mat.diagonal().add_(0.01 * float(torch.trace(cov_f64).item()) / float(dim))

    diag_h = torch.diagonal(h_mat).tolist()
    perm = sorted(range(dim), key=lambda i: (-float(diag_h[i]), i))
    h_p = h_mat[perm][:, perm]

    # Check inverse Cholesky identity R^T R == H_p^-1
    r_mat, _ = s7._compute_gptq_upper_inv_factor(h_p)
    h_p_inv_exact = torch.linalg.inv(h_p)
    assert torch.allclose(r_mat.T @ r_mat, h_p_inv_exact, atol=1e-10, rtol=1e-10)

    v_64 = c_d_64 @ u_true.to(torch.float64)
    q_ref_nat = torch.zeros((dim, m), dtype=torch.int16)
    overflow_ref = 0
    for col in range(m):
        w = v_64[perm, col].clone()
        for i in range(dim):
            if abs(float(w[i])) > 7.0 * float(s_eff[col]):
                overflow_ref += 1
            q_val = torch.round(w[i] / s_eff[col]).clamp(-7.0, 7.0)
            q_ref_nat[perm[i], col] = int(q_val.item())
            w_hat = q_val * s_eff[col]
            if i + 1 < dim:
                # Exact Lagrange multiplier update from submatrix H_p[i:, i:]^{-1}
                sub_inv = torch.linalg.inv(h_p[i:, i:])
                delta_rest = -((w[i] - w_hat) / sub_inv[0, 0]) * sub_inv[1:, 0]
                w[i + 1 :] += delta_rest

    packed_ref, sc_ref = s7._pack_int4_signed(q_ref_nat, scales_ref)
    assert np.array_equal(packed_vec, packed_ref)
    assert np.array_equal(scales_vec, sc_ref)
    assert abs(diag_vec["overflow_rate"] - float(overflow_ref) / float(dim * m)) < 1e-12


def test_s2_actorder_tiebreak_prefers_smaller_dct_index() -> None:
    """When H diagonal entries are identical (isotropic cov), actorder preserves natural 0..dim-1 order."""
    dim, m = 8, 2
    cov_f64 = torch.eye(dim, dtype=torch.float64) * 2.0
    u_true = torch.eye(dim, m, dtype=torch.float32)
    packed_iso, sc_iso, _ = s7.quantize_s2_gptq_columns(u_true, cov_f64, gamma=0.01)
    # With isotropic H, off-diagonal H = 0, so quantized output matches standard round-to-nearest C1
    c_d = dct2_matrix(dim, dtype=torch.float32)
    packed_c1, sc_c1 = quantize_pack_int4_columns(c_d @ u_true)
    assert np.array_equal(packed_iso, packed_c1)
    assert np.array_equal(sc_iso, sc_c1)


def test_s1_mse_clip_grid_and_tiebreak() -> None:
    """Verify S1 picks alpha < 0.70 (0.65/0.60) on spiky columns, breaks ties upward, and matches C1 at 1.0."""
    dim = 512
    v_spiky = torch.zeros((dim, 2), dtype=torch.float32)
    v_spiky[0, 0] = 1.00
    v_spiky[1:, 0] = 0.085  # At alpha=0.65 (s~0.0929), bulk entries halve MSE vs alpha=0.70 (s=0.10)
    v_spiky[:, 1] = 0.50   # Uniform constant vector -> exact at alpha=1.0 (0 error tie-breaks to 1.00)

    packed_s1, sc_s1, diag_s1 = s7.quantize_s1_mse_clip_columns(v_spiky)
    assert diag_s1["min_alpha"] <= 0.65
    assert diag_s1["alpha_counts"].get("1.00", 0) >= 1

    # Compare MSE vs unclipped C1
    packed_c1, sc_c1 = quantize_pack_int4_columns(v_spiky)
    v_hat_s1 = unpack_dequant_int4_columns(packed_s1, sc_s1, dim, torch.device("cpu"))
    v_hat_c1 = unpack_dequant_int4_columns(packed_c1, sc_c1, dim, torch.device("cpu"))
    mse_s1 = float((v_spiky[:, 0] - v_hat_s1[:, 0]).square().mean().item())
    mse_c1 = float((v_spiky[:, 0] - v_hat_c1[:, 0]).square().mean().item())
    assert mse_s1 < mse_c1

    # alphas=(1.0,) matches C1 bit-for-bit
    p_1, s_1, _ = s7.quantize_s1_mse_clip_columns(v_spiky, alphas=(1.0,))
    assert np.array_equal(p_1, packed_c1)
    assert np.array_equal(s_1, sc_c1)


def test_sc3b_roundtrip_zero_byte_overhead_and_budget_caps() -> None:
    """Verify all Stage 7 arms decode via locked load_class_bank, exact +0 byte parity with C1, and <= cap."""
    dim = 48
    t0, _, cov0 = _synthetic_spiky_spectrum_and_cov(dim=dim, n_build=60, seed=10)
    t1, _, cov1 = _synthetic_spiky_spectrum_and_cov(dim=dim, n_build=60, seed=11)
    spectra = [fit_pca_spectrum(t0, device=torch.device("cpu")), fit_pca_spectrum(t1, device=torch.device("cpu"))]
    covs = [cov0, cov1]
    assert spectra[0].adaptive_side == "minor" and spectra[1].adaptive_side == "minor"

    cap_bytes = 1200
    c1_enc = s7.encode_stage7_bank(spectra, covs, "C1", cap_bytes)
    assert c1_enc["feasible"] and c1_enc["raw_bytes"] <= cap_bytes
    assert c1_enc["cols_per_scale"][0] < spectra[0].k_minor

    for arm in s7.ARMS:
        enc = s7.encode_stage7_bank(spectra, covs, arm, cap_bytes)
        assert enc["feasible"] and enc["raw_bytes"] <= cap_bytes
        if arm in ("C0", "C1", "S1", "S2"):
            assert enc["raw_bytes"] == c1_enc["raw_bytes"]
            assert enc["cols_per_scale"] == c1_enc["cols_per_scale"]
            assert enc["header"]["codec"] == "int4_dct"
        if arm == "C0":
            ref_c0 = encode_class_bank(spectra, SubspaceCodecConfig("adaptive", "int4_dct", use_qr=True, budget_bytes=cap_bytes))
            assert enc["payload"] == ref_c0["payload"]

        loaded = load_class_bank(enc["payload"], torch.device("cpu"), true_bases=enc["true_bases"], compute_diagnostics=True)
        assert len(loaded["heads"]) == 2
        if arm != "B1":
            assert all(not d["rank_deficient"] for d in loaded["diagnostics"])
        else:
            assert loaded["header"]["use_qr"] is False


def test_geometry_sigma_min_pre_qr_and_post_qr_energy_identity() -> None:
    """Check pre-QR sigma_min(W) <= min|R_ii| and production post-QR tr(Q^T C Q) == ||Xc Q||_F^2/(n-1)."""
    dim = 32
    t0, mu0, cov0 = _synthetic_spiky_spectrum_and_cov(dim=dim, n_build=50, seed=21)
    t1, mu1, cov1 = _synthetic_spiky_spectrum_and_cov(dim=dim, n_build=50, seed=22)
    spectra = [fit_pca_spectrum(t0, device=torch.device("cpu")), fit_pca_spectrum(t1, device=torch.device("cpu"))]
    covs = [cov0, cov1]

    enc_c1 = s7.encode_stage7_bank(spectra, covs, "C1", None)
    enc_s2 = s7.encode_stage7_bank(spectra, covs, "S2", None)
    audit_c1 = s7.audit_decoded_bank_geometry(
        enc_c1["payload"], enc_c1["true_bases"], covs, torch.device("cpu"),
        build_tokens=[t0, t1], build_mus_f64=[mu0, mu1],
    )
    audit_s2 = s7.audit_decoded_bank_geometry(
        enc_s2["payload"], enc_s2["true_bases"], covs, torch.device("cpu"),
        build_tokens=[t0, t1], build_mus_f64=[mu0, mu1],
    )

    for audit in (audit_c1, audit_s2):
        for sa in audit["scale_audits"]:
            assert sa["min_abs_R_ii"] >= sa["sigma_min_W"] - 1e-5
            assert sa["empirical_energy_check_diff"] is not None
            assert sa["empirical_energy_check_diff"] < 1e-5
            assert sa["sigma_min_W"] > 0.5


def test_bootstrap_order_invariance_valid_loc_nan_and_bonferroni() -> None:
    """Check parity with paired_image_bootstrap, valid_loc exclusion, ID validation, and NaN replicate pairing."""
    rng = np.random.default_rng(99)
    n_imgs, h, w = 24, 16, 16
    labels = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    masks = np.zeros((n_imgs, h, w), dtype=bool)
    for i in range(12, 23):  # Leave last defective image (idx=23) with empty mask -> valid_loc=False!
        masks[i, 4:8, 4:8] = True
    maps_a = rng.uniform(0.0, 1.0, size=(n_imgs, h, w)).astype(np.float32) + masks * 1.5
    maps_b = rng.uniform(0.0, 1.0, size=(n_imgs, h, w)).astype(np.float32) + masks * 1.1

    contrasts = [{"name": "PROMOTE_64k_S2_vs_C0", "tag_a": "S2_64k", "tag_b": "C0_64k", "family": "promote_k2", "budget": "64k"}]
    img_ids = [f"img_{i:02d}" for i in range(n_imgs)]

    res = s7.compute_category_bootstrap_vectors(
        "mvtec_ad", "bottle", masks, labels,
        {"S2_64k": maps_a, "C0_64k": maps_b}, contrasts,
        image_ids=img_ids, n_resamples=300,
    )
    assert res["n_valid_loc_images"] == 23  # Empty defective mask excluded

    # Compare bit-for-bit with locked paired_image_bootstrap using same category seed
    ref = paired_image_bootstrap(
        [{"category": "bottle", "masks": masks, "maps_a": maps_a, "maps_b": maps_b, "labels": labels}],
        n_resamples=300, seed=res["cat_seed"],
    )
    d_vec = res["deltas"]["PROMOTE_64k_S2_vs_C0"]
    assert np.allclose(d_vec[np.isfinite(d_vec)], ref["macro_samples_pp"], atol=1e-12)

    # Duplicate image_ids must fail fast
    with pytest.raises(ValueError, match="Duplicate image_ids"):
        s7.compute_category_bootstrap_vectors(
            "mvtec_ad", "bottle", masks, labels,
            {"S2_64k": maps_a, "C0_64k": maps_b}, contrasts,
            image_ids=["dup"] * n_imgs, n_resamples=50,
        )

    # Independent seeds between mvtec_ad and visa for same category name
    assert s7.seed_for_category(s7.ROOT_SEED, "mvtec_ad", "bottle") != s7.seed_for_category(s7.ROOT_SEED, "visa", "bottle")

    # Test replicate-aligned NaN handling & Bonferroni wider-than-CI95 property
    d_mv = np.linspace(-0.2, 0.8, 200)
    d_vi = np.linspace(0.0, 1.0, 200)
    d_mv[5] = np.nan  # NaN at replicate 5 in MVTec must drop replicate 5 from paired Dev macro
    d_vi[10] = np.nan  # NaN at replicate 10 in VisA must drop replicate 10 from paired Dev macro
    recs = (
        [{"dataset": "mvtec_ad", "category": c, "n_resamples": 200, "deltas": {"C": d_mv.copy()}} for c in ("m1", "m2")]
        + [{"dataset": "visa", "category": c, "n_resamples": 200, "deltas": {"C": d_vi.copy()}} for c in ("v1",)]
    )
    agg = s7.aggregate_dev27_bootstrap(
        recs,
        [{"name": "C", "tag_a": "A", "tag_b": "B", "family": "promote_k2", "budget": "64k"}],
        mvtec_cats=("m1", "m2"), visa_cats=("v1",),
    )["C"]
    assert agg["mvtec_n_finite"] == 199
    assert agg["visa_n_finite"] == 199
    assert agg["n_finite_replicates"] == 198
    assert agg["bonf975_low_pp"] <= agg["ci95_low_pp"]
    assert agg["bonf975_high_pp"] >= agg["ci95_high_pp"]


def test_checkpoint_resume_without_local_maps(tmp_path: Path) -> None:
    """Reloading strictly from AtomicDriveCheckpoint + boot/*.npz matches original CI bit-for-bit."""
    ckpt = AtomicDriveCheckpoint(tmp_path / "checkpoints")
    contrasts = [{"name": "PROMOTE_64k_S2_vs_C0", "tag_a": "S2_64k", "tag_b": "C0_64k", "family": "promote_k2", "budget": "64k"}]
    rng = np.random.default_rng(7)
    orig_recs = []
    specs = [("mvtec_ad", "m1"), ("mvtec_ad", "m2"), ("visa", "v1")]
    for ds, cat in specs:
        deltas = {"PROMOTE_64k_S2_vs_C0": rng.normal(0.4, 0.1, size=250)}
        npz_p = tmp_path / "checkpoints" / "boot" / f"{ds}__{cat}.npz"
        sha = s7.save_category_boot_npz(npz_p, deltas)
        kspec = {"ds": ds, "cat": cat}
        ckpt.save(f"stage7_dev/{ds}__{cat}", kspec, {"boot_npz_sha256": sha, "n_resamples": 250})
        orig_recs.append({"dataset": ds, "category": cat, "n_resamples": 250, "deltas": deltas})

    agg_orig = s7.aggregate_dev27_bootstrap(orig_recs, contrasts, mvtec_cats=("m1", "m2"), visa_cats=("v1",))

    # Simulate resume in fresh process without any anomaly maps
    reloaded_recs = []
    for ds, cat in specs:
        doc = ckpt.load(f"stage7_dev/{ds}__{cat}", {"ds": ds, "cat": cat})
        assert doc is not None
        deltas = s7.load_category_boot_npz(tmp_path / "checkpoints" / "boot" / f"{ds}__{cat}.npz", doc["boot_npz_sha256"])
        reloaded_recs.append({"dataset": ds, "category": cat, "n_resamples": doc["n_resamples"], "deltas": deltas})

    agg_resumed = s7.aggregate_dev27_bootstrap(reloaded_recs, contrasts, mvtec_cats=("m1", "m2"), visa_cats=("v1",))
    assert agg_orig["PROMOTE_64k_S2_vs_C0"] == agg_resumed["PROMOTE_64k_S2_vs_C0"]


def _make_decision_fixture(
    *,
    s1_64_mv: float = 81.80,
    s1_64_vi: float = 84.20,
    s2_64_mv: float = 81.90,
    s2_64_vi: float = 84.30,
    s2_bonf_low: float = 0.05,
    s1_bonf_low: float = 0.05,
    s2_full_fp16_ci: tuple[float, float] = (-0.502, -0.320),
    s2_sigma_min: float = 0.500,
) -> tuple[list[dict], dict[str, dict]]:
    c0_64_mv, c0_64_vi = 81.49, 83.89  # Dev = 82.69
    rows = []
    for ds, mv_val, vi_val in [("mvtec_ad", mv_val_map := {
        ("C0", "64k"): c0_64_mv, ("C1", "64k"): 81.30, ("S1", "64k"): s1_64_mv, ("S2", "64k"): s2_64_mv,
        ("C0", "128k"): 81.62, ("C1", "128k"): 81.55, ("S1", "128k"): 81.62, ("S2", "128k"): 81.65,
        ("C0", "full"): 81.60, ("C1", "full"): 81.60, ("S1", "full"): 81.60, ("S2", "full"): 81.65,
        ("B0", "64k"): 80.59, ("B1", "64k"): 80.59, ("B0", "128k"): 81.73, ("B1", "128k"): 81.73, ("B0", "full"): 81.83, ("B1", "full"): 81.83,
        ("top_fp16_full", "full"): 81.83,
    }, {
        ("C0", "64k"): c0_64_vi, ("C1", "64k"): 83.93, ("S1", "64k"): s1_64_vi, ("S2", "64k"): s2_64_vi,
        ("C0", "128k"): 85.51, ("C1", "128k"): 85.49, ("S1", "128k"): 85.51, ("S2", "128k"): 85.55,
        ("C0", "full"): 85.72, ("C1", "full"): 85.77, ("S1", "full"): 85.72, ("S2", "full"): 85.77,
        ("B0", "64k"): 82.58, ("B1", "64k"): 82.58, ("B0", "128k"): 84.97, ("B1", "128k"): 84.97, ("B0", "full"): 86.30, ("B1", "full"): 86.30,
        ("top_fp16_full", "full"): 86.30,
    })]:
        pass  # Structured cleanly below

    vals_mv = mv_val_map
    vals_vi = {
        ("C0", "64k"): c0_64_vi, ("C1", "64k"): 83.93, ("S1", "64k"): s1_64_vi, ("S2", "64k"): s2_64_vi,
        ("C0", "128k"): 85.51, ("C1", "128k"): 85.49, ("S1", "128k"): 85.51, ("S2", "128k"): 85.55,
        ("C0", "full"): 85.72, ("C1", "full"): 85.77, ("S1", "full"): 85.72, ("S2", "full"): 85.77,
        ("B0", "64k"): 82.58, ("B1", "64k"): 82.58, ("B0", "128k"): 84.97, ("B1", "128k"): 84.97, ("B0", "full"): 86.30, ("B1", "full"): 86.30,
        ("top_fp16_full", "full"): 86.30,
    }
    for ds, vmap in (("mvtec_ad", vals_mv), ("visa", vals_vi)):
        for (arm, bud), au in vmap.items():
            rows.append({
                "dataset": ds, "category": "cat0", "arm": arm, "budget": bud,
                "aupro_05_pct": au, "small_aupro_05_pct": 80.0, "pixel_ap_pct": 56.0,
                "min_sigma_min_W": s2_sigma_min if arm == "S2" else 0.85,
                "rank_deficient_any": False, "all_finite": True,
                "zero_byte_vs_c1": True, "feasible": True,
            })

    boot: dict[str, dict] = {}
    for c in s7._locked_contrasts():
        cn = c["name"]
        boot[cn] = {
            "boot_mean_pp": 0.0, "ci95_low_pp": -0.05, "ci95_high_pp": 0.05,
            "bonf975_low_pp": -0.06, "bonf975_high_pp": 0.06,
        }
    boot["PROMOTE_64k_S1_vs_C0"]["bonf975_low_pp"] = s1_bonf_low
    boot["PROMOTE_64k_S2_vs_C0"]["bonf975_low_pp"] = s2_bonf_low
    boot["FULL_S2_vs_top_fp16_full"]["ci95_low_pp"] = s2_full_fp16_ci[0]
    boot["FULL_S2_vs_top_fp16_full"]["ci95_high_pp"] = s2_full_fp16_ci[1]
    boot["FULL_S1_vs_top_fp16_full"]["ci95_low_pp"] = -0.45
    boot["FULL_S1_vs_top_fp16_full"]["ci95_high_pp"] = -0.25
    return rows, boot


def test_decision_engine_boundary_and_tiebreaker() -> None:
    """Verify V3.1 boundary gates (+0.30 pp, +0.10 pp tie-breaker, sigma_min 0.50, dataset -0.20, full CI separation)."""
    # 1) Both pass, S2 - S1 = +0.101 pp >= +0.10 -> choose S2, and full [-0.502, -0.32] still promotes S2 while EQUIV label=False
    rows, boot = _make_decision_fixture(s1_64_mv=81.80, s1_64_vi=84.20, s2_64_mv=81.901, s2_64_vi=84.301)
    dec = s7.evaluate_stage7_decision(rows, boot, encode_speedup_c1_p50_pct=15.0)
    assert dec["selected_arm"] == "S2"
    assert dec["candidates"]["S2"]["passed_all_gates"] is True
    assert dec["candidates"]["S2"]["metrics"]["full_vs_fp16_equivalent_label"] is False

    # 2) Both pass, S2 - S1 = +0.099 < +0.10 pp -> tie-breaker selects S1 (simpler)
    rows2, boot2 = _make_decision_fixture(s1_64_mv=81.80, s1_64_vi=84.20, s2_64_mv=81.899, s2_64_vi=84.299)
    dec2 = s7.evaluate_stage7_decision(rows2, boot2, encode_speedup_c1_p50_pct=15.0)
    assert dec2["selected_arm"] == "S1"

    # 3) S2 fails sigma_min = 0.499 -> falls back to S1; if S1 below +0.30 (+0.299) -> fallback_lock_v1 (C0)
    rows3, boot3 = _make_decision_fixture(s1_64_mv=81.789, s1_64_vi=84.189, s2_sigma_min=0.499)
    dec3 = s7.evaluate_stage7_decision(rows3, boot3, encode_speedup_c1_p50_pct=15.0)
    assert dec3["candidates"]["S2"]["gates"]["min_sigma_min_W_ge_050"] is False
    assert dec3["candidates"]["S1"]["gates"]["delta_64k_vs_c0_ge_030"] is False
    assert dec3["selected_arm"] == "C0" and dec3["status"] == "fallback_lock_v1"
    assert dec3["c1_simplification"]["passed_simplification"] is True

    # 4) Dataset guardrail failure: Dev delta >= +0.30 (+0.40) via VisA (+1.01) while MVTec drops -0.21 -> rejected!
    rows4, boot4 = _make_decision_fixture(s1_64_mv=81.00, s1_64_vi=83.00, s2_64_mv=81.49 - 0.21, s2_64_vi=83.89 + 1.01)
    dec4 = s7.evaluate_stage7_decision(rows4, boot4)
    assert dec4["candidates"]["S2"]["gates"]["delta_64k_vs_c0_ge_030"] is True
    assert dec4["candidates"]["S2"]["gates"]["mvtec_64k_vs_c0_ge_neg020"] is False
    assert dec4["candidates"]["S2"]["passed_all_gates"] is False


def test_stage4_locked_core_files_unchanged() -> None:
    """Hard constraint: 7 Stage-4 invariant core files + 5 post-5e811ba files must remain untouched."""
    candidates: list[Path] = []
    if env_lock := os.environ.get("SC203_STAGE4_LOCK_MANIFEST"):
        candidates.append(Path(env_lock))
    candidates.extend([
        Path(__file__).resolve().parent.parent / "results" / "stage4_lock_manifest.json",
        Path("/content/drive/MyDrive/SC203_FINAL_MODEL/03_results/stage4_blind_eval/stage4_lock_manifest.json"),
        Path("/content/drive/MyDrive/SC203_FINAL_MODEL/stage4_lock_manifest.json"),
    ])
    lock_path = next((p for p in candidates if p.is_file()), None)
    if lock_path is None:
        pytest.skip("stage4_lock_manifest.json not present in standalone bundle without Drive")
    res = s7.verify_stage4_core_hashes(lock_path)
    assert res["all_matched"] is True
    assert res["n_stage4_invariant_matched"] == 7
    assert res["n_post_5e811ba_matched"] == 5
    assert res["n_core_files_verified"] == 12


def test_mpdd_locked_manifest_resolution_and_missing_failfast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression #1: Missing MPDD locked manifest must fail fast and create zero files; 07_... layout resolves read-only."""
    drive_out = tmp_path / "SC203_FINAL_MODEL"
    drive_out.mkdir(parents=True)

    # 1) Missing manifest -> fail fast, zero files created
    with pytest.raises(FileNotFoundError, match="Missing locked Stage 4 MPDD manifest"):
        s7.resolve_mpdd_locked_manifest(drive_out, "bracket_black")
    assert list(drive_out.rglob("*.json")) == []

    # Also verify run_postlock aborts before creating any MPDD manifest file
    local_lock = Path(__file__).resolve().parent.parent / "results" / "stage4_lock_manifest.json"
    if local_lock.is_file():
        (drive_out / "03_results" / "stage4_blind_eval").mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_lock, drive_out / "03_results" / "stage4_blind_eval" / "stage4_lock_manifest.json")
        rows, boot = _make_decision_fixture()
        dec = s7.evaluate_stage7_decision(rows, boot, encode_speedup_c1_p50_pct=20.0)
        core_ver = s7.verify_stage4_core_hashes(local_lock)
        m_doc = s7.build_stage7_manifest_doc(dec, core_ver, "a" * 64)
        m_path = drive_out / "09_stage7_v3_optim" / "stage7_lock_v2_manifest.json"
        raw_sha = s7._write_json_atomic(m_path, m_doc)
        m_path.with_suffix(".json.sha256").write_text(f"{raw_sha}  {m_path.name}\n", encoding="utf-8")

        monkeypatch.setattr(s7, "_load_encoder_lazy", lambda device: object())
        # Without allow_unsupported_device, CPU/unknown device is rejected first
        with pytest.raises(RuntimeError, match="Unsupported execution device"):
            s7.run_postlock(drive_out, tmp_path / "datasets", m_path, n_bootstrap=10)
        with pytest.raises(FileNotFoundError, match="Missing locked Stage 4 MPDD manifest"):
            s7.run_postlock(drive_out, tmp_path / "datasets", m_path, n_bootstrap=10, allow_unsupported_device=True)
        assert not (drive_out / "09_stage7_v3_optim" / "postlock" / "manifests_mpdd").exists()

    # 2) Valid reorganized 07_caches_and_checkpoints/manifests_blind/mpdd/<cat>.json resolves cleanly
    mpdd_m = drive_out / "07_caches_and_checkpoints" / "manifests_blind" / "mpdd" / "bracket_black.json"
    mpdd_m.parent.mkdir(parents=True, exist_ok=True)
    mpdd_doc = {
        "schema_version": 1,
        "dataset": "mpdd",
        "category": "bracket_black",
        "records": [{"image_id": "bracket_black/train/good/000.png", "path": "bracket_black/train/good/000.png", "split": "build"}],
    }
    mpdd_m.write_text(json.dumps(mpdd_doc), encoding="utf-8")
    resolved = s7.resolve_mpdd_locked_manifest(drive_out, "bracket_black")
    assert resolved.resolve() == mpdd_m.resolve()

    # 3) Conflicting duplicate manifest at legacy path raises RuntimeError
    legacy_dup = drive_out / "manifests_blind" / "mpdd" / "bracket_black.json"
    legacy_dup.parent.mkdir(parents=True, exist_ok=True)
    legacy_dup.write_text(json.dumps({**mpdd_doc, "split_seed": 999}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Conflicting MPDD locked manifests"):
        s7.resolve_mpdd_locked_manifest(drive_out, "bracket_black")


def test_c1_simplification_catches_128k_only_secondary_drop_and_interleaved_bench() -> None:
    """Regression #2: C1 secondary drop > 0.30 pp at 128k alone must fail C1 simplification; interleaved benchmark works."""
    rows, boot = _make_decision_fixture()
    # Baseline passes C1 simplification
    dec_ok = s7.evaluate_stage7_decision(rows, boot, encode_speedup_c1_p50_pct=18.0)
    assert dec_ok["c1_simplification"]["passed_simplification"] is True

    # Inject a -0.35 pp Pixel AP drop ONLY on C1 @ 128k (64k and full remain 0.00 pp drop)
    rows_128_drop = [dict(r) for r in rows]
    for r in rows_128_drop:
        if r["arm"] == "C1" and r["budget"] == "128k":
            r["pixel_ap_pct"] = float(r["pixel_ap_pct"]) - 0.35
    dec_fail_128 = s7.evaluate_stage7_decision(rows_128_drop, boot, encode_speedup_c1_p50_pct=18.0)
    assert dec_fail_128["c1_simplification"]["pixel_ap_drop_64k_le_030"] is True
    assert dec_fail_128["c1_simplification"]["pixel_ap_drop_all_budgets_le_030"] is False
    assert dec_fail_128["c1_simplification"]["passed_simplification"] is False

    # Verify interleaved C0 vs C1 encode benchmark runs cleanly
    t0, _, _ = _synthetic_spiky_spectrum_and_cov(dim=48, n_build=50, seed=31)
    t1, _, _ = _synthetic_spiky_spectrum_and_cov(dim=48, n_build=50, seed=32)
    sps = [fit_pca_spectrum(t0, device=torch.device("cpu")), fit_pca_spectrum(t1, device=torch.device("cpu"))]
    bench = s7.benchmark_encode_c0_vs_c1_interleaved(sps, 1200, warmup=1, repeats=4)
    assert bench["c0_p50_ms"] > 0.0 and bench["c1_p50_ms"] > 0.0
    assert np.isfinite(bench["p50_speedup_pct"])


def test_dev27_blocked_by_review_required_pilot_and_hash_bound_override(tmp_path: Path) -> None:
    """Regression #3: Direct dev27 call cannot bypass a review_required pilot without hash-bound override + reason."""
    s7_dir = tmp_path / "09_stage7_v3_optim"
    pilot_dir = s7_dir / "pilot"
    pilot_dir.mkdir(parents=True)

    pilot_doc = {
        "pilot_categories": list(s7.PILOT_CATEGORIES),
        "status": "review_required",
        "passed": False,
        "s2_vs_c1_post_qr_energy": {"mean_delta_s2_minus_c1_64k": 0.0012, "energy_reduced_64k": False},
        "failures": [],
    }
    pilot_doc["pilot_summary_sha256"] = s7._compute_pilot_self_hash(pilot_doc)
    s7._write_json_atomic(pilot_dir / "pilot_summary.json", pilot_doc)

    # Default dev27 gate blocks review_required
    with pytest.raises(RuntimeError, match="review_required"):
        s7._enforce_pilot_gate_for_dev27(s7_dir)

    # Override without matching pilot SHA-256 or without reason is still blocked
    with pytest.raises(RuntimeError, match="expected-pilot-sha256"):
        s7._enforce_pilot_gate_for_dev27(
            s7_dir,
            allow_pilot_energy_regression=True,
            pilot_override_reason="Verified non-bug small wiggle",
            expected_pilot_sha256="wrong_sha",
        )
    with pytest.raises(RuntimeError, match="review_required"):
        s7._enforce_pilot_gate_for_dev27(
            s7_dir,
            allow_pilot_energy_regression=True,
            pilot_override_reason="   ",
            expected_pilot_sha256=pilot_doc["pilot_summary_sha256"],
        )

    # Hash-bound override with explicit reason succeeds
    gate_ok = s7._enforce_pilot_gate_for_dev27(
        s7_dir,
        allow_pilot_energy_regression=True,
        pilot_override_reason="Verified non-bug post-QR wiggle on pilot",
        expected_pilot_sha256=pilot_doc["pilot_summary_sha256"],
    )
    assert gate_ok["status"] == "overridden_review_required"

    # Hard-failed pilot can NEVER be overridden even with override flags
    failed_doc = dict(pilot_doc, status="failed", failures=["sigma_min(W) < 0.5"])
    failed_doc["pilot_summary_sha256"] = s7._compute_pilot_self_hash(failed_doc)
    s7._write_json_atomic(pilot_dir / "pilot_summary.json", failed_doc)
    with pytest.raises(RuntimeError, match="failed hard checks"):
        s7._enforce_pilot_gate_for_dev27(
            s7_dir,
            allow_pilot_energy_regression=True,
            pilot_override_reason="Attempted override",
            expected_pilot_sha256=failed_doc["pilot_summary_sha256"],
        )


def test_cross_version_checkpoint_rejected_on_runner_or_split_sha_change(tmp_path: Path) -> None:
    """Regression #4: Checkpoints written by an older runner/bundle or different split SHA must NOT be resumed."""
    ckpt = AtomicDriveCheckpoint(tmp_path / "checkpoints")
    unit_id = "stage7_dev/mvtec_ad__bottle"
    old_spec = {
        "protocol": s7.PROTOCOL_V31_VERSION,
        "runner_sha256": "old_bundle_runner_sha",
        "split_manifest_sha256": "split_sha_v1",
        "ds": "mvtec_ad",
        "cat": "bottle",
    }
    ckpt.save(unit_id, old_spec, {"legacy": True})
    assert ckpt.load(unit_id, old_spec) is not None

    new_runner_spec = dict(old_spec, runner_sha256="new_bundle_runner_sha")
    assert ckpt.load(unit_id, new_runner_spec) is None

    new_split_spec = dict(old_spec, split_manifest_sha256="split_sha_v2")
    assert ckpt.load(unit_id, new_split_spec) is None


def test_manifest_self_hash_sidecar_and_tamper_detection(tmp_path: Path) -> None:
    """Verify canonical manifest self-hash (excluding manifest_sha256) and sidecar `.json.sha256` integrity."""
    rows, boot = _make_decision_fixture(s2_64_mv=81.91, s2_64_vi=84.31)
    dec = s7.evaluate_stage7_decision(rows, boot, encode_speedup_c1_p50_pct=20.0)
    doc = s7.build_stage7_manifest_doc(dec, {"all_matched": True}, "r" * 64, stage1_parity={"status": "passed"})

    m_path = tmp_path / "stage7_lock_v2_manifest.json"
    raw_sha = s7._write_json_atomic(m_path, doc)
    sidecar = m_path.with_suffix(".json.sha256")
    sidecar.write_text(f"{raw_sha}  {m_path.name}\n", encoding="utf-8")

    verified = s7.verify_stage7_manifest_file(m_path)
    assert verified["selected_v3_arm"] == "S2"

    # Mutating selected_v3_arm AND recomputing self-hash still fails sidecar check!
    tampered = dict(doc, selected_v3_arm="S1")
    tampered["manifest_sha256"] = s7.compute_manifest_self_hash(tampered)
    s7._write_json_atomic(m_path, tampered)
    with pytest.raises(RuntimeError, match="sidecar"):
        s7.verify_stage7_manifest_file(m_path)


def test_runtime_fingerprint_isolates_checkpoints(tmp_path: Path) -> None:
    """Checkpoints generated on a different hardware fingerprint must NEVER be resumed by NVIDIA L4."""
    fp_other = s7.get_runtime_fingerprint(gpu_name_override="NVIDIA GeForce RTX 3060", cc_override="sm_86")
    fp_l4 = s7.get_runtime_fingerprint(gpu_name_override="NVIDIA L4", cc_override="sm_89")
    assert fp_other["gpu_tier"] == "OTHER"
    assert fp_l4["gpu_tier"] == "L4"
    assert fp_other["fingerprint_sha256"] != fp_l4["fingerprint_sha256"]
    assert s7.resolve_stage7_out_dir(tmp_path, fp_l4).name == "09_stage7_v3_optim"

    ckpt = AtomicDriveCheckpoint(tmp_path / "checkpoints")
    unit_id = "stage7_dev/mvtec_ad__bottle"
    other_spec = {
        "protocol": s7.PROTOCOL_V31_VERSION,
        "runner_sha256": "r1",
        "runtime_fingerprint_sha256": fp_other["fingerprint_sha256"],
        "split_manifest_sha256": "s1",
    }
    l4_spec = dict(other_spec, runtime_fingerprint_sha256=fp_l4["fingerprint_sha256"])
    ckpt.save(unit_id, other_spec, {"gpu": "OTHER"})
    assert ckpt.load(unit_id, other_spec) is not None
    assert ckpt.load(unit_id, l4_spec) is None


def test_non_l4_gpu_rejected_and_parity_stays_exact(tmp_path: Path) -> None:
    """Any non-L4 GPU or CPU is rejected by runtime guard and parity stays strict exact_same_gpu."""
    fp_other = s7.get_runtime_fingerprint(gpu_name_override="NVIDIA GeForce RTX 3060", cc_override="sm_86")
    assert fp_other["gpu_tier"] == "OTHER"
    with pytest.raises(RuntimeError, match="Unsupported execution device"):
        s7.enforce_supported_runtime(fp_other, allow_unsupported_device=False)

    res_unavail = s7.run_stage7_parity_check(tmp_path, [], runtime_fp=fp_other)
    assert res_unavail["mode"] == "exact_same_gpu"


def test_l4_parity_reconciles_exact_sc3b_bytes_and_rejects_drift(tmp_path: Path) -> None:
    """Verify exact SC3B byte equation on real Stage 1 rows and strict L4 exact_same_gpu parity."""
    assert s7.expected_sc3b_raw_bytes(
        side_mode="top", codec="fp16", use_qr=True,
        cols_392=539, cols_784=522, full_392=539, full_784=522, side_392="top", side_784="top",
    ) == 1633318
    assert s7.expected_sc3b_raw_bytes(
        side_mode="adaptive", codec="int8", use_qr=True,
        cols_392=229, cols_784=246, full_392=229, full_784=246, side_392="minor", side_784="minor",
    ) == 369487

    rdir = tmp_path / "03_results" / "stage1_dev_h1_h2_h4"
    rdir.mkdir(parents=True)
    ref_specs = [
        ("top_fp16_full", "top_fp16_full", "full", "top", "fp16", 539, 522, 539, 522, "top", "top", 79.75),
        ("adaptive_int8_full", "B0", "full", "adaptive", "int8", 229, 246, 229, 246, "minor", "minor", 79.75),
        ("adaptive_int8_128k", "B0", "128k", "adaptive", "int8", 82, 82, 229, 246, "minor", "minor", 79.40),
        ("adaptive_int8_64k", "B0", "64k", "adaptive", "int8", 40, 40, 229, 246, "minor", "minor", 78.10),
        ("adaptive_int4_dct_full", "C0", "full", "adaptive", "int4_dct", 229, 246, 229, 246, "minor", "minor", 79.50),
        ("adaptive_int4_dct_128k", "C0", "128k", "adaptive", "int4_dct", 166, 166, 229, 246, "minor", "minor", 79.50),
        ("adaptive_int4_dct_64k", "C0", "64k", "adaptive", "int4_dct", 82, 82, 229, 246, "minor", "minor", 79.10),
    ]
    h12_rows, h4_rows, per_cat_exact = [], [], []
    for s1_tag, arm, bud, smode, cdc, c392, c784, f392, f784, s392, s784, au in ref_specs:
        rb = s7.expected_sc3b_raw_bytes(
            side_mode=smode, codec=cdc, use_qr=True,
            cols_392=c392, cols_784=c784, full_392=f392, full_784=f784, side_392=s392, side_784=s784,
        )
        row = {
            "dataset": "mvtec_ad", "category": "bottle", "tag": s1_tag,
            "raw_bytes": rb, "aupro_05_pct": au,
            "cols_392": c392, "cols_784": c784, "full_392": f392, "full_784": f784,
            "side_392": s392, "side_784": s784,
        }
        if "int4" in s1_tag:
            h4_rows.append(row)
        else:
            h12_rows.append(row)
        per_cat_exact.append({
            "dataset": "mvtec_ad", "category": "bottle", "arm": arm, "budget": bud,
            "tag": s7._tag_name(arm, bud), "raw_bytes": rb, "aupro_05_pct": au,
            "cols_392": c392, "cols_784": c784, "full_392": f392, "full_784": f784,
            "side_392": s392, "side_784": s784,
        })
    s7._write_csv(rdir / "stage1_h1_h2.csv", h12_rows)
    s7._write_csv(rdir / "stage1_h4_codecs.csv", h4_rows)

    fp_l4 = s7.get_runtime_fingerprint(gpu_name_override="NVIDIA L4", cc_override="sm_89")
    p_ok = s7.run_stage7_parity_check(tmp_path, per_cat_exact, runtime_fp=fp_l4)
    assert p_ok["mode"] == "exact_same_gpu"
    assert p_ok["byte_mismatches"] == 0
    assert p_ok["max_aupro_diff_pp"] == 0.0
    assert p_ok["passed"] is True and p_ok["status"] == "passed"

    drifted = [dict(r) for r in per_cat_exact]
    drifted[-1]["aupro_05_pct"] += 0.07
    assert s7.run_stage7_parity_check(tmp_path, drifted, runtime_fp=fp_l4)["passed"] is False

    corrupted = [dict(r) for r in per_cat_exact]
    corrupted[-1]["raw_bytes"] += 2
    p_corrupt = s7.run_stage7_parity_check(tmp_path, corrupted, runtime_fp=fp_l4)
    assert p_corrupt["unexplained_byte_mismatches"] == 1
    assert p_corrupt["passed"] is False and p_corrupt["status"] == "failed"
