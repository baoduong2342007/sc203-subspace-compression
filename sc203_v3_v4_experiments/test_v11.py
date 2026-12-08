import torch
import torch.nn.functional as F
from sc203_bplus.subspace_codec import fit_pca_spectrum
import run_v11_breakthrough as v11

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Verify CNN forward shape on 448x448
if v11.ENC_WRN50_PATH.exists():
    cnn = v11.load_offline_wrn50_l12(v11.ENC_WRN50_PATH, dev)
    y = cnn(torch.randn(2, 3, 448, 448, device=dev, dtype=torch.float16))
    assert y.shape == (2, 3136, 768) and torch.isfinite(y).all(), y.shape
    print("WRN50_L12 OK:", y.shape, flush=True)
    del cnn, y
else:
    print("WRN50_L12 SKIPPED: set SC203_WRN50_PATH", flush=True)

g = torch.Generator().manual_seed(0)
b0 = F.normalize(torch.randn(10, 784, 768, generator=g), dim=-1)
b1 = F.normalize(torch.randn(10, 784, 768, generator=g), dim=-1)
b2 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
b3 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
b4 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
sp0, sp1, sp2, sp3, sp4 = [fit_pca_spectrum(b, device=dev) for b in (b0, b1, b2, b3, b4)]
bd2 = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)
be2 = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)
bd3 = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)

for name, tri, dual_pos, mb in [
    ("v11_surgical", False, False, 0.0),
    ("v11_trihybrid", True, True, 0.15),
]:
    if tri:
        rs = [sp0, sp2, sp3, sp4]
        cs = [sp0, sp2, sp3, None]
        br = [b0, b2, b3, b4]
        bc = [b0, b2, b3, None]
        cr = [b0[:4], b2[:4], b3[:4], b4[:4]]
        cc = [b0[:4], b2[:4], b3[:4], None]
        tr = [b0[:3], b2[:3], b3[:3], b4[:3]]
        tc = [b0[:3], b2[:3], b3[:3], None]
        sw = (0.16, 0.28, 0.36, 0.20)
        cw = (0.28, 0.16, 0.16, 0.0)
    else:
        rs = [sp0, sp2, sp3]
        cs = [sp0, sp2, sp3]
        br = [b0, b2, b3]
        bc = [b0, b2, b3]
        cr = [b0[:4], b2[:4], b3[:4]]
        cc = [b0[:4], b2[:4], b3[:4]]
        tr = [b0[:3], b2[:3], b3[:3]]
        tc = [b0[:3], b2[:3], b3[:3]]
        sw = (0.20, 0.35, 0.45)
        cw = (0.28, 0.16, 0.16)

    enc = v11.encode_v11_bank(
        rs, cs, br, bc, cr, cc,
        pos_sp_a=sp0, pos_build_a=b0, pos_cal_a=b0[:4],
        pos_sp_b=(sp1 if dual_pos else None), pos_build_b=(b1 if dual_pos else None), pos_cal_b=(b1[:4] if dual_pos else None),
        build_v2_d=bd2, build_v2_e=be2, build_v3_d=bd3,
        cal_v2_d=bd2[:4], cal_v2_e=be2[:4], cal_v3_d=bd3[:4],
        scale_weights=sw, alloc_weights=sw, ctx_weights=cw,
        maxboost_w=mb, budget_bytes=256 * 1024, device=dev,
    )
    assert enc["feasible"] and enc["raw_bytes"] <= 256 * 1024, (name, enc["raw_bytes"])
    ld = v11.load_v11_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
    assert not any(d["rank_deficient"] for d in ld["diagnostics"]), ld["diagnostics"]
    sc, mp = v11.score_v11_bank(
        tr, tc, ld, dev, pos_tok_a=b0[:3], pos_tok_b=(b1[:3] if dual_pos else None),
        v2_deep=bd2[:3], v2_early=be2[:3], v3_deep=bd3[:3],
        ctx_weights=cw, maxboost_w=mb,
    )
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()
    print(f"{name:15s} OK | kib={enc['raw_bytes']/1024:6.2f} | cols={enc['cols_per_scale']} | sc={sc.mean():.4f}", flush=True)
