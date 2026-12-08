"""Verify realistic 768-D feasibility & column budgets for 256 KiB, 128 KiB, and 64 KiB in run_v14_dev27_final."""

import torch
from sc203_bplus.subspace_codec import fit_pca_spectrum
from run_v11_breakthrough import load_v11_bank
from run_v14_breakthrough import encode_v14_bank, score_v14_bank

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

def _mk768(n, p, d=768, r=24):
    w = torch.randn(r, d)
    x = torch.randn(n, p, r) @ w + 0.08 * torch.randn(n, p, d)
    return torch.nn.functional.normalize(x, dim=-1)

b0, c0 = _mk768(8, 196, 768), _mk768(4, 196, 768)
b1, c1 = _mk768(8, 400, 768), _mk768(4, 400, 768)
b2, c2 = _mk768(8, 400, 768), _mk768(4, 400, 768)
bc, cc = _mk768(8, 400, 768), _mk768(4, 400, 768)
gd, gdc = torch.randn(8, 1536), torch.randn(4, 1536)
s0, s1, s2, sc = (fit_pca_spectrum(x, device=dev) for x in (b0, b1, b2, bc))

configs = [
    ("256k", 256, (0.28, 0.16, 0.16, 0.0), (0.18, 0.30, 0.37, 0.15), 32, 512, True,  True,  (12, 8, 12)),
    ("128k", 128, (0.24, 0.0,  0.0,  0.0), (0.18, 0.30, 0.38, 0.14), 16, 256, True,  True,  (4,  0,  4)),
    ("64k",   64, (0.0,  0.0,  0.0,  0.0), (0.17, 0.32, 0.39, 0.12), 16, 128, False, False, (4,  0,  4)),
]
for name, bk, cw, aw, cdims, ncent, upos, ugh, ghks in configs:
    enc = encode_v14_bank(
        [s0, s1, s2, sc], [s0, s1, s2, None],
        [b0, b1, b2, bc], [b0, b1, b2, None],
        [c0, c1, c2, cc], [c0, c1, c2, None],
        pos_sp_a=s0, pos_build_a=b0, pos_cal_a=c0,
        build_v2_d=(gd if ugh else None), build_v2_e=(gd if ugh else None), build_v3_d=(gd if ugh else None),
        cal_v2_d=(gdc if ugh else None), cal_v2_e=(gdc if ugh else None), cal_v3_d=(gdc if ugh else None),
        scale_weights=(0.18, 0.30, 0.36, 0.48), alloc_weights=aw, ctx_weights=cw,
        tail_div_per_scale=(2.5, 2.5, 2.5, 2.5), ctx_dims=cdims, n_centers=ncent,
        use_pos_head=upos, use_ghead=ugh, gh_ks=ghks, cnn_gate_t=1.6, cnn_gate_s=0.40, budget_bytes=bk * 1024, device=dev,
    )
    ld = load_v11_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
    rdef = any(d["rank_deficient"] for d in ld["diagnostics"])
    sc_out, mp = score_v14_bank(
        [c0, c1, c2, cc], [c0, c1, c2, None], ld, dev,
        pos_tok_a=(c0 if upos else None), v2_deep=(gdc if ugh else None), v2_early=(gdc if ugh else None), v3_deep=(gdc if ugh else None),
        ctx_weights=cw, cnn_scale_idx=3, cnn_gate_t=1.6, cnn_gate_s=0.40,
    )
    assert enc["feasible"] and not rdef and all(c >= 10 for c in enc["cols_per_scale"]), (name, enc["raw_bytes"], enc["cols_per_scale"], rdef)
    print(f"{name:5s} OK | kib={enc['raw_bytes']/1024:6.2f}/{bk} | cols={enc['cols_per_scale']} | rdef={int(rdef)} | sc0={float(sc_out[0]):.3f}")
