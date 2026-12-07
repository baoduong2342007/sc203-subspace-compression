"""CPU unit tests for V5 breakthrough modules (byte budget, self-gating, zero NaN)."""

from __future__ import annotations

import unittest

import torch

from sc203_bplus.subspace_codec import fit_pca_spectrum, load_class_bank
from exp_codecs_and_v4 import encode_v4_bank
from exp_v5_breakthrough import (
    apply_neighborhood_aggregation,
    apply_v5_map_fusion,
    calibrate_and_fuse_v5_maps,
    fit_pos_and_ctx_heads,
    score_pos_and_ctx_maps,
)


class TestV5Modules(unittest.TestCase):
    def test_self_gating_and_budget_under_256k(self):
        rng = torch.Generator().manual_seed(0)
        dim = 768
        # Aligned object: identical component at center (14, 14), random slight noise elsewhere
        base_img = torch.randn((1, 28, 28, dim), generator=rng) * 0.2
        build_aligned = base_img.repeat(12, 1, 1, 1) + torch.randn((12, 28, 28, dim), generator=rng) * 0.05
        # Put a strong distinct feature in center patch (10:18, 10:18)
        build_aligned[:, 10:18, 10:18, :32] += 2.0
        build_tok = build_aligned.reshape(12, 784, dim)
        build_nb = apply_neighborhood_aggregation(build_tok, alpha=0.35)
        self.assertEqual(build_nb.shape, build_tok.shape)

        sp0 = fit_pca_spectrum(build_nb, ev_threshold=0.99)
        sp1 = fit_pca_spectrum(torch.randn((12, 784, dim), generator=rng) * 0.2, ev_threshold=0.99)

        extras = fit_pos_and_ctx_heads(sp0, build_nb, use_pos=True, use_ctx=True, n_ctx_centers=64)
        extra_bytes = sum(arr.nbytes for arr in extras.values())
        self.assertLess(extra_bytes, 24_000)
        r2_aligned = float(extras["pos_meta"].astype(float)[3])
        self.assertGreater(r2_aligned, 0.65)

        # Test missing component at center -> high d_pos at center
        test_missing = build_aligned[:2].clone()
        test_missing[1, 10:18, 10:18, :32] -= 2.0  # missing component in image 1!
        test_tok = test_missing.reshape(2, 784, dim)
        pos_maps, ctx_maps = score_pos_and_ctx_maps(test_tok, sp0.mu, extras, torch.device("cpu"), batch_size=2)
        self.assertIsNotNone(pos_maps)
        self.assertIsNotNone(ctx_maps)
        self.assertGreater(float(pos_maps[1].max().item()), float(pos_maps[0].max().item()) * 3.0)

        # Test unaligned random class -> r2_align auto-gates pos head to ~0
        rand_build = torch.randn((12, 784, dim), generator=rng) * 1.5
        sp_rand = fit_pca_spectrum(rand_build, ev_threshold=0.99)
        extras_rand = fit_pos_and_ctx_heads(sp_rand, rand_build, use_pos=True, use_ctx=False)
        r2_rand = float(extras_rand["pos_meta"].astype(float)[3])
        self.assertLess(r2_rand, 0.30)
        pos_rand, _ = score_pos_and_ctx_maps(rand_build[:2], sp_rand.mu, extras_rand, torch.device("cpu"), batch_size=2)
        self.assertLess(float(pos_rand.mean().item()), 2.0)

        # Check full bank encoding <= 256 KiB
        fusion_stats = calibrate_and_fuse_v5_maps(torch.rand(4, 224, 224), pos_maps, ctx_maps, r2_align=r2_aligned)
        extras["v5_fusion"] = fusion_stats
        enc = encode_v4_bank(
            [sp0, sp1], codec="int4_dct", use_gptq=True, use_soft_weights=False,
            budget_bytes=256 * 1024, extra_arrays=extras, device=torch.device("cpu"),
        )
        self.assertTrue(enc["feasible"])
        self.assertLessEqual(enc["raw_bytes"], 256 * 1024)
        ld = load_class_bank(enc["payload"], torch.device("cpu"), true_bases=enc["true_bases"])
        for d in ld["diagnostics"]:
            self.assertFalse(d["rank_deficient"])
        sc, fmap = apply_v5_map_fusion(torch.rand(2, 224, 224), pos_maps, ctx_maps, ld["extra_arrays"]["v5_fusion"])
        self.assertTrue(torch.isfinite(sc).all() and torch.isfinite(fmap).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
