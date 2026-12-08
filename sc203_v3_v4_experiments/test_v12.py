"""Unit & geometry verification test for V12 (WRN50SplitL1L2, half-shift TTA unshift exactness, encode/score <= 256 KiB)."""

import torch
from sc203_bplus.subspace_codec import fit_pca_spectrum
from run_v11_breakthrough import ENC_WRN50_PATH, load_v11_bank
from run_v12_breakthrough import (
    encode_v12_bank,
    load_offline_wrn50_split,
    score_v12_bank,
    shift_image_half_patch,
    unshift_half_cell,
)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Verify WRN50SplitL1L2 shapes
if ENC_WRN50_PATH.exists():
    cnn = load_offline_wrn50_split(ENC_WRN50_PATH, dev)
    t1, t2 = cnn(torch.randn(2, 3, 448, 448, device=dev, dtype=torch.float16))
    assert t1.shape == (2, 3136, 256) and t2.shape == (2, 3136, 512), (t1.shape, t2.shape)
    print("WRN50SplitL1L2 OK:", t1.shape, t2.shape)
else:
    print("WRN50SplitL1L2 SKIPPED: set SC203_WRN50_PATH")

# 2. Verify Half-Patch Shift -> Unshift geometry (exact peak alignment!)
# Create a 56x56 map where an impulse moved from (10, 20) to (10.5, 20.5) (split across (10,20),(10,21),(11,20),(11,21))
m_sh = torch.zeros(1, 1, 56, 56, device=dev)
m_sh[0, 0, 10:12, 20:22] = 1.0
m_un = unshift_half_cell(m_sh)
peak_val = float(m_un[0, 0, 10, 20].item())
max_val = float(m_un.max().item())
assert abs(peak_val - 1.0) < 1e-5 and abs(max_val - 1.0) < 1e-5, (peak_val, max_val)
img_dummy = torch.arange(784 * 784, dtype=torch.float32).reshape(1, 1, 784, 784)
img_sh = shift_image_half_patch(img_dummy, 7)
assert float(img_sh[0, 0, 7, 7]) == float(img_dummy[0, 0, 0, 0])
print(f"Half-Shift Geometry OK | peak_at_(10,20)={peak_val:.6f}")

# 3. Verify V12 encode/load/score with realistic low-rank tokens (k_minor > 0!)
torch.manual_seed(0)
def _mk(n, p, d, r=8):
    w = torch.randn(r, d)
    x = torch.randn(n, p, r) @ w + 0.05 * torch.randn(n, p, d)
    return torch.nn.functional.normalize(x, dim=-1)

b0, c0 = _mk(10, 196, 64), _mk(8, 196, 64)
b1, c1 = _mk(10, 784, 64), _mk(8, 784, 64)
b2, c2 = _mk(10, 784, 64), _mk(8, 784, 64)
bc, cc = _mk(10, 784, 48), _mk(8, 784, 48)
gd = torch.randn(10, 128)
gdc = torch.randn(8, 128)

s0 = fit_pca_spectrum(b0, device=dev)
s1 = fit_pca_spectrum(b1, device=dev)
s2 = fit_pca_spectrum(b2, device=dev)
sc = fit_pca_spectrum(bc, device=dev)

enc = encode_v12_bank(
    [s0, s1, s2, sc], [s0, s1, s2, sc],
    [b0, b1, b2, bc], [b0, b1, b2, bc],
    [c0, c1, c2, cc], [c0, c1, c2, cc],
    cal_raw_sh=[None, c1, c2, None], cal_ctx_sh=[None, c1, c2, None],
    pos_sp_a=s0, pos_build_a=b0, pos_cal_a=c0,
    pos_sp_b=s0, pos_build_b=b0, pos_cal_b=c0,
    build_v2_d=gd, build_v2_e=gd, build_v3_d=gd,
    cal_v2_d=gdc, cal_v2_e=gdc, cal_v3_d=gdc,
    scale_weights=(0.18, 0.30, 0.36, 0.18),
    alloc_weights=(0.18, 0.30, 0.40, 0.12),
    ctx_weights=(0.28, 0.16, 0.16, 0.25),
    ctx_dims_per_scale=(16, 16, 16, 16),
    ctx_centers_per_scale=(64, 64, 64, 32),
    cnn_gate_mode="pos_boost",
    gh_ks=(8, 6, 8),
    budget_bytes=256 * 1024,
    device=dev,
)
assert enc["feasible"], f"Not feasible: {enc['raw_bytes']}"
ld = load_v11_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
assert not any(d["rank_deficient"] for d in ld["diagnostics"])
img_sc, mp = score_v12_bank(
    [c0, c1, c2, cc], [c0, c1, c2, cc], ld, dev,
    test_raw_sh=[None, c1, c2, None], test_ctx_sh=[None, c1, c2, None],
    pos_tok_a=c0, pos_tok_b=c0, v2_deep=gdc, v2_early=gdc, v3_deep=gdc,
    ctx_weights=(0.28, 0.16, 0.16, 0.25),
    cnn_scale_idx=3, cnn_gate_mode="pos_boost",
)
assert img_sc.shape == (8,) and mp.shape == (8, 224, 224) and torch.isfinite(mp).all()
print(f"V12 Full Smoke OK | kib={enc['raw_bytes']/1024:.2f} | cols={enc['cols_per_scale']} | sc0={float(img_sc[0]):.4f}")
