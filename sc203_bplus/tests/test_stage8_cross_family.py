"""CPU unit tests for SC203 Stage 8B Cross-Family Backbone & Block-Group Ablation."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from sc203_bplus.runners.stage7_v3_optim import verify_stage4_core_hashes
from sc203_bplus.runners.stage8_cross_family import (
    DINO_BLOCK_GROUPS,
    aggregate_wrn50_layer2_layer3,
    build_normalized_transform,
    compute_basis_geometry_diagnostics,
    evaluate_single_scale_cross_family_category,
    holm_bonferroni_adjust,
)
from sc203_bplus.subspace_codec import fit_pca_spectrum


def _make_spectrum_tokens(n_imgs: int, side_p: int, dim: int, *, low_rank: bool, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    if low_rank:
        # Rapid decay -> k_top << dim / 2 (so adaptive_side == "top")
        scales = torch.cat([torch.linspace(10.0, 2.0, steps=max(4, dim // 6)), torch.full((dim - max(4, dim // 6),), 0.02)])
    else:
        # Flat heavy tail -> k_top > dim / 2 (so adaptive_side == "minor")
        scales = torch.linspace(1.5, 0.4, steps=dim)
    z = torch.randn((n_imgs, side_p * side_p, dim), generator=g, dtype=torch.float32) * scales[None, None, :]
    q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g, dtype=torch.float32))
    return (z @ q.T).contiguous()


def test_wrn50_patchcore_aggregation_shape_and_transform():
    g = torch.Generator(device="cpu").manual_seed(7)
    l2 = torch.randn((2, 512, 28, 28), generator=g, dtype=torch.float16)
    l3 = torch.randn((2, 1024, 14, 14), generator=g, dtype=torch.float16)
    tok = aggregate_wrn50_layer2_layer3(l2, l3)
    assert tok.shape == (2, 784, 1536)
    assert torch.isfinite(tok).all()

    tf_cc = build_normalized_transform(224, "center-crop")
    tf_ff = build_normalized_transform(224, "full-frame")
    assert tf_cc is not None and tf_ff is not None
    assert all(len(v) == 4 for v in DINO_BLOCK_GROUPS.values())


def test_cross_family_forced_minor_and_adaptive_routing_both_regimes():
    dev = torch.device("cpu")
    masks = np.zeros((4, 224, 224), dtype=bool)
    masks[2:, 90:110, 90:110] = True
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    valid_loc = np.ones(4, dtype=bool)

    for low_rank, expected_side in ((False, "minor"), (True, "top")):
        b_tok = _make_spectrum_tokens(8, 4, 64, low_rank=low_rank, seed=101 if low_rank else 202)
        t_tok = _make_spectrum_tokens(4, 4, 64, low_rank=low_rank, seed=303 if low_rank else 404)
        spec = fit_pca_spectrum(b_tok, device=dev)
        assert spec.adaptive_side == expected_side

        cap = 2048
        rows, diags, maps = evaluate_single_scale_cross_family_category(
            "synth_bb", "mvtec_ad", "bottle", b_tok, t_tok, labels, masks, valid_loc, dev, budget_bytes=cap
        )
        by_arm = {r["arm"]: r for r in rows}

        # Every 64k-budgeted arm must strictly obey <= cap
        for arm_k in ("minor_raw_rtn", "minor_C1", "minor_S2", "top_left_dct_s1", "top_left_dct_s2", "adaptive_C1", "adaptive_S2"):
            assert by_arm[arm_k]["feasible"] == 1
            assert by_arm[arm_k]["raw_bytes"] <= cap

        # Forced-minor C1 and S2 MUST use identical rank & source columns
        assert by_arm["minor_C1"]["m_cols"] == by_arm["minor_S2"]["m_cols"]
        assert by_arm["minor_raw_rtn"]["m_cols"] == by_arm["minor_S2"]["m_cols"]

        # When adaptive_side == "top", adaptive_S2 and adaptive_C1 MUST match identically (top_s1)
        if expected_side == "top":
            assert np.array_equal(maps["adaptive_S2_64k"], maps["adaptive_C1_64k"])
            assert np.array_equal(maps["adaptive_S2_64k"], maps["top_s1_64k"])
        else:
            assert np.array_equal(maps["adaptive_S2_64k"], maps["minor_S2_64k"])
            assert np.array_equal(maps["adaptive_C1_64k"], maps["minor_C1_64k"])

        # Diagnostics must include dimension-aware spikiness, zero-code frac & M3 bound
        assert len(diags) == 3
        for dg in diags:
            assert dg["sqrtD_peak_median_raw"] > 0.0
            assert 0.0 <= dg["zero_code_frac_raw"] <= 1.0
            assert dg["m3_bound_holds"] == 1.0


def test_compute_basis_geometry_diagnostics_standalone():
    dev = torch.device("cpu")
    b_tok = _make_spectrum_tokens(6, 4, 48, low_rank=False, seed=99)
    sp = fit_pca_spectrum(b_tok, device=dev)
    u = sp.evecs[:, -8:]
    dg = compute_basis_geometry_diagnostics(sp, u, side="minor", device=dev)
    assert dg["dim"] == 48 and dg["m_cols"] == 8
    assert dg["peak_to_l2_max_raw"] <= 1.0 + 1e-9
    assert dg["all_zero_cols_dct"] == 0


def test_holm_bonferroni_adjust_exact():
    adj = holm_bonferroni_adjust({"wrn50": 0.01, "clip_b16": 0.04})
    assert abs(adj["wrn50"] - 0.02) < 1e-12
    assert abs(adj["clip_b16"] - 0.04) < 1e-12

    adj2 = holm_bonferroni_adjust({"a": 0.03, "b": 0.02, "c": 0.6})
    assert abs(adj2["b"] - 0.06) < 1e-12
    assert abs(adj2["a"] - 0.06) < 1e-12
    assert abs(adj2["c"] - 0.6) < 1e-12


def test_stage4_core_and_stage8_runner_untouched():
    pkg_root = Path(__file__).resolve().parents[1]
    lock_p = pkg_root / "results" / "stage4_lock_manifest.json"
    if lock_p.is_file():
        res = verify_stage4_core_hashes(lock_p)
        assert res["all_matched"] is True
        assert res["n_core_files_verified"] == 12
    # Existing stage8_paper_closure.py must remain unchanged so live Session 1+2 hash is preserved
    s8_runner = pkg_root / "runners" / "stage8_paper_closure.py"
    assert sha256(s8_runner.read_bytes()).hexdigest() == "b4fdec2e74d0ecefab9c0dd9e2f03294c143d944ceffca93c7f6e13c4e3a2e1a"
