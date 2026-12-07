"""CPU unit tests for Direction 1 and Direction 2 codecs before GPU runs."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from sc203_bplus.subspace_codec import fit_pca_spectrum, load_class_bank
from exp_codecs_and_v4 import (
    compute_build_spectral_leakage,
    compute_layout_descriptor,
    encode_dir1_arm,
    encode_v4_bank,
    fit_compact_global_layout_head,
    apply_v4_blend_and_score,
    score_compact_global_layout_head,
    score_v4_raw_maps,
)


def _make_spiked_spectra(dim: int = 128, n_tok: int = 1024, seed: int = 0):
    rng = torch.Generator().manual_seed(seed)
    # Create sharp spiked spectrum mimicking DINOv2 (top modes large, minor tail flat)
    q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=rng))
    evals = torch.cat([
        torch.linspace(50.0, 2.0, 32),
        torch.linspace(0.4, 0.05, dim - 32),
    ])
    x0 = torch.randn((n_tok, dim), generator=rng) * evals.sqrt()[None, :]
    tokens0 = x0 @ q.T + 0.3
    x1 = torch.randn((n_tok, dim), generator=rng) * evals.sqrt()[None, :]
    tokens1 = x1 @ q.T - 0.2
    return fit_pca_spectrum(tokens0, ev_threshold=0.99), fit_pca_spectrum(tokens1, ev_threshold=0.99)


class TestExpCodecs(unittest.TestCase):
    def test_dir1_bytes_roundtrip_and_leakage(self):
        sp0, sp1 = _make_spiked_spectra(dim=128, n_tok=1024, seed=42)
        budget = 8192  # 8 KiB
        results = {}
        for arm in ("B0", "B1", "C0", "C1", "S1", "S1_H", "S2", "S2_Hclip", "S2_QRCD", "S2_W4060"):
            enc = encode_dir1_arm([sp0, sp1], arm, budget_bytes=budget, device=torch.device("cpu"))
            self.assertTrue(enc["feasible"], f"{arm} failed feasibility")
            self.assertLessEqual(enc["raw_bytes"], budget, f"{arm} exceeded budget")
            loaded = load_class_bank(enc["payload"], torch.device("cpu"), true_bases=enc["true_bases"])
            for d in loaded["diagnostics"]:
                self.assertFalse(d["rank_deficient"], f"{arm} rank deficient")
            leak0, top0 = compute_build_spectral_leakage(sp0, loaded["heads"][0]["Q"])
            results[arm] = (leak0, top0)

        # GPTQ S2 must strictly reduce build leakage vs C1 on spiked spectrum
        self.assertLess(results["S2"][0], results["C1"][0])
        self.assertLessEqual(results["S2_QRCD"][1], results["S2"][1] + 1e-5)

    def test_v4_pipeline_roundtrip_and_budget(self):
        sp0, sp1 = _make_spiked_spectra(dim=768, n_tok=900, seed=7)
        budget = 256 * 1024
        gd = torch.randn(12, 1536)
        early = torch.randn(12, 1536)
        tok392 = torch.randn(12, 784, 768)
        layout = compute_layout_descriptor(tok392)
        gh_extras = fit_compact_global_layout_head(gd, early, layout, gd[:6], early[:6], layout[:6], torch.rand(6))

        enc = encode_v4_bank(
            [sp0, sp1],
            codec="int4_dct",
            use_gptq=True,
            use_soft_weights=True,
            budget_bytes=budget,
            extra_arrays=gh_extras,
            device=torch.device("cpu"),
        )
        self.assertTrue(enc["feasible"])
        self.assertLessEqual(enc["raw_bytes"], budget)
        loaded = load_class_bank(enc["payload"], torch.device("cpu"), true_bases=enc["true_bases"])
        tok784 = torch.randn(4, 3136, 768)
        rmaps = score_v4_raw_maps([tok392[:4], tok784], loaded, torch.device("cpu"), batch_size=4)
        sc, fmap = apply_v4_blend_and_score(rmaps, sharp_blend=True)
        gsc = score_compact_global_layout_head(sc, gd[:4], early[:4], layout[:4], loaded["extra_arrays"])
        self.assertEqual(tuple(fmap.shape), (4, 224, 224))
        self.assertTrue(torch.isfinite(gsc).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
