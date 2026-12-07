"""Smoke verification test for V14 (Heavy-Tail Calibration math + SC3B encode/load/score)."""

import torch
from sc203_bplus.subspace_codec import fit_pca_spectrum
from run_v11_breakthrough import load_v11_bank
from run_v14_breakthrough import encode_v14_bank, fit_tail_aware_qcal, score_v14_bank

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Verify heavy-tail calibration enlarges spread on spiky data, leaves Gaussian unchanged!
torch.manual_seed(0)
g = torch.randn(4, 1, 56, 56)
qc_g0 = fit_tail_aware_qcal(g, tail_div=0.0)
qc_g1 = fit_tail_aware_qcal(g, tail_div=2.5)
assert abs(float(qc_g0[1, 0]) - float(qc_g1[1, 0])) < 0.05, (qc_g0, qc_g1)

spiky = g.clone()
spiky[:, :, :5, :5] = 20.0  # ~0.8% heavy specular spikes!
qc_s0 = fit_tail_aware_qcal(spiky, tail_div=0.0)
qc_s1 = fit_tail_aware_qcal(spiky, tail_div=2.5)
assert float(qc_s1[1, 0]) > 4.0 * float(qc_s0[1, 0]), (qc_s0, qc_s1)
print(f"Heavy-Tail QCal OK | gauss={float(qc_g0[1,0]):.2f}->{float(qc_g1[1,0]):.2f} | spiky={float(qc_s0[1,0]):.2f}->{float(qc_s1[1,0]):.2f}")

# 2. Full V14 encode/load/score
def _mk(n, p, d, r=8):
    w = torch.randn(r, d)
    x = torch.randn(n, p, r) @ w + 0.05 * torch.randn(n, p, d)
    return torch.nn.functional.normalize(x, dim=-1)

b0, c0 = _mk(10, 196, 64), _mk(8, 196, 64)
b1, c1 = _mk(10, 784, 64), _mk(8, 784, 64)
b2, c2 = _mk(10, 784, 64), _mk(8, 784, 64)
bc, cc = _mk(10, 784, 64), _mk(8, 784, 64)
gd, gdc = torch.randn(10, 128), torch.randn(8, 128)
s0, s1, s2, sc = (fit_pca_spectrum(x, device=dev) for x in (b0, b1, b2, bc))

enc = encode_v14_bank(
    [s0, s1, s2, sc], [s0, s1, s2, None],
    [b0, b1, b2, bc], [b0, b1, b2, None],
    [c0, c1, c2, cc], [c0, c1, c2, None],
    cal_raw_hf=[c0, c1, c2, cc], cal_ctx_hf=[c0, c1, c2, None],
    pos_sp_a=s0, pos_build_a=b0, pos_cal_a=c0,
    build_v2_d=gd, build_v2_e=gd, build_v3_d=gd,
    cal_v2_d=gdc, cal_v2_e=gdc, cal_v3_d=gdc,
    scale_weights=(0.18, 0.30, 0.36, 0.38),
    alloc_weights=(0.18, 0.32, 0.42, 0.08),
    ctx_weights=(0.28, 0.16, 0.16, 0.0),
    tail_div_per_scale=(0.0, 0.0, 0.0, 2.5),
    cnn_softcap=6.0, ctx_dims=16, n_centers=64, gh_ks=(8, 6, 8),
    budget_bytes=256 * 1024, device=dev,
)
assert enc["feasible"]
ld = load_v11_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
assert not any(d["rank_deficient"] for d in ld["diagnostics"])
sc_out, mp = score_v14_bank(
    [c0, c1, c2, cc], [c0, c1, c2, None], ld, dev,
    test_raw_hf=[c0, c1, c2, cc], test_ctx_hf=[c0, c1, c2, None],
    pos_tok_a=c0, v2_deep=gdc, v2_early=gdc, v3_deep=gdc,
    ctx_weights=(0.28, 0.16, 0.16, 0.0), cnn_softcap=6.0,
)
assert sc_out.shape == (8,) and mp.shape == (8, 224, 224) and torch.isfinite(mp).all()
print(f"V14 Full Smoke OK | kib={enc['raw_bytes']/1024:.2f} | cols={enc['cols_per_scale']} | hflip={enc['enable_hflip']} | sc0={float(sc_out[0]):.4f}")
