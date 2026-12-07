import torch
import torch.nn.functional as F
from sc203_bplus.subspace_codec import fit_pca_spectrum
import run_v10_breakthrough as v10

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = torch.Generator().manual_seed(0)
b0 = F.normalize(torch.randn(10, 784, 768, generator=g), dim=-1)
b1 = F.normalize(torch.randn(10, 784, 768, generator=g), dim=-1)
b2 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
b3 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
sp0, sp1, sp2, sp3 = [fit_pca_spectrum(b, device=dev) for b in (b0, b1, b2, b3)]
bd2 = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)
be2 = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)
bd3 = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)

for name, is_4s, use_pos, wb, use_v3gh in [
    ("v10_3s_radnorm", False, False, 0.0, False),
    ("v10_3s_pos_whiten", False, True, 0.5, True),
    ("v10_4s_full", True, True, 0.5, True),
]:
    if is_4s:
        specs = [sp0, sp1, sp2, sp3]
        bt = [b0, b1, b2, b3]
        ct = [b0[:4], b1[:4], b2[:4], b3[:4]]
        tt = [b0[:3], b1[:3], b2[:3], b3[:3]]
        sw = (0.15, 0.15, 0.32, 0.38)
        nc = 384
    else:
        specs = [sp0, sp2, sp3]
        bt = [b0, b2, b3]
        ct = [b0[:4], b2[:4], b3[:4]]
        tt = [b0[:3], b2[:3], b3[:3]]
        sw = (0.20, 0.35, 0.45)
        nc = 512

    enc = v10.encode_v10_bank(
        specs, specs, bt, bt, ct, ct,
        build_v2_d=bd2, build_v2_e=be2, build_v3_d=bd3,
        cal_v2_d=bd2[:4], cal_v2_e=be2[:4], cal_v3_d=bd3[:4],
        scale_weights=sw, alloc_weights=sw, ctx_dims=32, n_centers=nc,
        use_radnorm=True, use_pos_head=use_pos, pos_radius=1,
        pos_weight=0.40, pos_tau=1.0, ctx_weight=0.18,
        whiten_beta=wb, use_v3_ghead=use_v3gh, budget_bytes=256 * 1024, device=dev,
    )
    assert enc["feasible"] and enc["raw_bytes"] <= 256 * 1024, (name, enc["raw_bytes"])
    ld = v10.load_v10_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
    assert not any(d["rank_deficient"] for d in ld["diagnostics"]), ld["diagnostics"]
    sc, mp = v10.score_v10_bank(
        tt, tt, ld, dev, v2_deep=bd2[:3], v2_early=be2[:3], v3_deep=bd3[:3],
        ctx_weight=0.18, pos_weight=0.40, pos_tau=1.0,
    )
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()
    print(f"{name:18s} OK | kib={enc['raw_bytes']/1024:6.2f} | cols={enc['cols_per_scale']} | sc={sc.mean():.4f}", flush=True)
