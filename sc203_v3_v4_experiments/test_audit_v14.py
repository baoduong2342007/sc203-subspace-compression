"""Regression tests for the audit of commit 04eea33. Run: PYTHONPATH=.:sc203_v3_v4_experiments pytest <this file>"""

import numpy as np
import pytest
import torch

from exp_paths import locked_manifest
from exp_small_bootstrap import category_deltas, protocol_verdict
from run_v11_breakthrough import load_v11_bank
from run_v14_breakthrough import SCORE_KEYS, encode_v14_bank, resolve_score_cfg, score_v14_bank
from sc203_bplus.datasets_extra import DATASET_SOURCES
from sc203_bplus.metrics import ExtendedLocalization
from sc203_bplus.subspace_codec import fit_pca_spectrum

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def bank():
    torch.manual_seed(0)

    def mk(n, p):
        x = torch.randn(n, p, 8) @ torch.randn(8, 64) + 0.05 * torch.randn(n, p, 64)
        return torch.nn.functional.normalize(x, dim=-1)

    b, c = [mk(6, p) for p in (196, 196, 196, 196)], [mk(4, p) for p in (196, 196, 196, 196)]
    sp = [fit_pca_spectrum(x, device=CPU) for x in b]
    enc = encode_v14_bank(
        sp, [*sp[:3], None], b, [*b[:3], None], c, [*c[:3], None],
        scale_weights=(0.18, 0.30, 0.36, 0.55), alloc_weights=(0.18, 0.30, 0.37, 0.15), ctx_weights=(0.28, 0.16, 0.16, 0.0),
        ctx_dims=8, n_centers=16, use_pos_head=False, use_ghead=False, cnn_gate_t=1.7, cnn_gate_s=0.40,
        budget_bytes=64 * 1024, device=CPU,
    )
    return enc, load_v11_bank(enc["payload"], CPU, compute_diagnostics=False), c


def test_bank_scores_from_payload_alone(bank):
    enc, ld, c = bank
    cfg = resolve_score_cfg(ld["header"], {})
    assert set(cfg) == set(SCORE_KEYS) and cfg["cnn_gate_t"] == 1.7
    _, from_header = score_v14_bank(c, [*c[:3], None], ld, CPU)
    _, explicit = score_v14_bank(c, [*c[:3], None], ld, CPU, ctx_weights=(0.28, 0.16, 0.16, 0.0), cnn_gate_t=1.7, cnn_gate_s=0.40)
    assert torch.equal(from_header, explicit) and enc["raw_bytes"] == len(enc["payload"]) <= 64 * 1024


def test_wrong_gate_is_rejected(bank):
    _, ld, c = bank
    with pytest.raises(ValueError, match="differ from the bank header"):
        score_v14_bank(c, [*c[:3], None], ld, CPU, cnn_gate_t=1.6)


def test_hflip_bank_needs_flipped_features(bank):
    _, ld, c = bank
    ld = {**ld, "header": {**ld["header"], "use_hflip_tta": True}}
    with pytest.raises(ValueError, match="flipped test features"):
        score_v14_bank(c, [*c[:3], None], ld, CPU)


def test_all_27_manifests_match_the_locked_protocol():
    for ds in ("mvtec_ad", "visa"):
        for cat in DATASET_SOURCES[ds]["categories"]:
            assert locked_manifest(ds, cat).exists()


def test_small_bootstrap_matches_exact_metric():
    rng = np.random.default_rng(0)
    masks = np.zeros((12, 64, 64), dtype=bool)
    for i in range(8):
        masks[i, 5 : 8 + i, 5 : 8 + i] = True
        masks[i, 40:42, 40 : 42 + i % 3] = True
    a = rng.normal(size=masks.shape) + 2.0 * masks
    b = rng.normal(size=masks.shape) + 1.2 * masks
    ev = ExtendedLocalization(masks).on_device(CPU)
    ea, eb = (ev.evaluate_device(torch.as_tensor(m), include_pixel_metrics=False) for m in (a, b))
    point, samples = category_deltas(masks, a, b, np.random.default_rng(1), n_resamples=200)
    assert point == pytest.approx([100 * (ea[k] - eb[k]) for k in ("aupro_05", "small_aupro_05")], abs=0.5)
    assert samples.shape == (2, 200) and np.isfinite(samples).all()
    same, zero = category_deltas(masks, a, a, np.random.default_rng(1), n_resamples=20)
    assert not same.any() and not zero.any()


@pytest.mark.parametrize("ci, expected", [
    ((0.911, 1.365), "WIN"), ((0.001, 0.031), "EQUIV"), ((-1.330, -0.676), "LOSS"), ((0.267, 0.883), "INCONCLUSIVE"),
])
def test_protocol_verdict(ci, expected):
    assert protocol_verdict(*ci) == expected
