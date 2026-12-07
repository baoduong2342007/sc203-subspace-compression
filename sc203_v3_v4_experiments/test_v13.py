"""Smoke & invariant verification test for V13 (Interior Reflect TTA border invariance + Auto-HFlip + Tight Gate SC3B)."""

import torch
from sc203_bplus.subspace_codec import fit_pca_spectrum
from run_v11_breakthrough import load_v11_bank
from run_v13_breakthrough import (
    blend_interior_shift,
    encode_v13_bank,
    score_v13_bank,
    shift_image_reflect,
)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Verify border is 100% untouched by blend_interior_shift even if m_sh has huge border spikes!
m_orig = torch.zeros(2, 1, 56, 56, device=dev)
m_sh = torch.zeros(2, 1, 56, 56, device=dev)
m_sh[:, :, 0, :] = 999.0
m_sh[:, :, -1, :] = 999.0
m_sh[:, :, :, 0] = 999.0
m_sh[:, :, :, -1] = 999.0
m_sh[:, :, 10:12, 20:22] = 2.0
bl = blend_interior_shift(m_orig, m_sh)
assert float(bl[:, :, 0, :].abs().max()) == 0.0
assert float(bl[:, :, -1, :].abs().max()) == 0.0
assert float(bl[:, :, :, 0].abs().max()) == 0.0
assert float(bl[:, :, :, -1].abs().max()) == 0.0
assert abs(float(bl[0, 0, 10, 20]) - 1.0) < 1e-5
img_d = torch.arange(1 * 3 * 64 * 64, dtype=torch.float32).reshape(1, 3, 64, 64)
img_r = shift_image_reflect(img_d, 7)
assert img_r.shape == img_d.shape and float(img_r[0, 0, 7, 7]) == float(img_d[0, 0, 0, 0])
print("Interior Reflect TTA Border Invariance OK!")

# 2. Verify full V13 encode/load/score with both Interior Shift TTA & Auto-HFlip TTA
torch.manual_seed(0)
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

enc = encode_v13_bank(
    [s0, s1, s2, sc], [s0, s1, s2, None],
    [b0, b1, b2, bc], [b0, b1, b2, None],
    [c0, c1, c2, cc], [c0, c1, c2, None],
    cal_raw_sh=[None, c1, c2, None], cal_ctx_sh=[None, c1, c2, None],
    cal_raw_hf=[c0, c1, c2, cc], cal_ctx_hf=[c0, c1, c2, None],
    pos_sp_a=s0, pos_build_a=b0, pos_cal_a=c0,
    build_v2_d=gd, build_v2_e=gd, build_v3_d=gd,
    cal_v2_d=gdc, cal_v2_e=gdc, cal_v3_d=gdc,
    scale_weights=(0.18, 0.30, 0.36, 0.22),
    alloc_weights=(0.18, 0.30, 0.37, 0.15),
    ctx_weights=(0.28, 0.16, 0.16, 0.0),
    ctx_dims=16, n_centers=64, gh_ks=(8, 6, 8),
    budget_bytes=256 * 1024, device=dev,
)
assert enc["feasible"]
ld = load_v11_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
assert not any(d["rank_deficient"] for d in ld["diagnostics"])
sc_out, mp = score_v13_bank(
    [c0, c1, c2, cc], [c0, c1, c2, None], ld, dev,
    test_raw_sh=[None, c1, c2, None], test_ctx_sh=[None, c1, c2, None],
    test_raw_hf=[c0, c1, c2, cc], test_ctx_hf=[c0, c1, c2, None],
    pos_tok_a=c0, v2_deep=gdc, v2_early=gdc, v3_deep=gdc,
    ctx_weights=(0.28, 0.16, 0.16, 0.0),
)
assert sc_out.shape == (8,) and mp.shape == (8, 224, 224) and torch.isfinite(mp).all()
print(f"V13 Full Smoke OK | kib={enc['raw_bytes']/1024:.2f} | cols={enc['cols_per_scale']} | hflip={enc['enable_hflip']} | sc0={float(sc_out[0]):.4f}")
