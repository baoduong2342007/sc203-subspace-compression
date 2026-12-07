import torch
import torch.nn.functional as F
from sc203_bplus.subspace_codec import fit_pca_spectrum
import run_v8_unified as v8

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = torch.Generator().manual_seed(0)
b0 = F.normalize(torch.randn(10, 196, 768, generator=g), dim=-1)
b1 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
b2 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
sp0, sp1, sp2 = [fit_pca_spectrum(b, device=dev) for b in (b0, b1, b2)]
bd = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)
be = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)

for name, use_ctx, use_qcal, wb, img_h, sc_mode in [
    ("v7_ref", False, False, 0.0, "none", "mtop1p"),
    ("sqrt_qcal", False, True, 0.0, "none", "mquant"),
    ("dualch_qcal", True, True, 0.0, "none", "mquant"),
    ("dualch_imgcal", True, True, 0.0, "imgcal", "imgcal"),
    ("dualch_full", True, True, 0.5, "ghead", "ghead"),
]:
    enc = v8.encode_v8_bank(
        [sp0, sp1, sp2], [b0, b1, b2], [b0[:4], b1[:4], b2[:4]],
        build_deep=bd, build_early=be, cal_deep=bd[:4], cal_early=be[:4],
        scale_weights=(0.20, 0.35, 0.45), alloc_weights=(0.20, 0.35, 0.45),
        use_context=use_ctx, ctx_dims=48, n_centers=256, use_qcal=use_qcal,
        cal_alpha=0.25, res_mode=("sq" if name == "v7_ref" else "sqrt"),
        ctx_weight=0.18, blur_weight=(0.25 if name == "dualch_full" else 0.0),
        whiten_beta=wb, img_head=img_h, budget_bytes=256 * 1024, device=dev,
    )
    assert enc["feasible"] and enc["raw_bytes"] <= 256 * 1024, (name, enc["raw_bytes"])
    ld = v8.load_v8_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
    assert not any(d["rank_deficient"] for d in ld["diagnostics"]), ld["diagnostics"]
    sc, mp = v8.score_v8_bank(
        [b0[:3], b1[:3], b2[:3]], ld, dev, deep_desc=bd[:3], early_desc=be[:3],
        res_mode=("sq" if name == "v7_ref" else "sqrt"), ctx_weight=0.18,
        blur_weight=(0.25 if name == "dualch_full" else 0.0), score_mode=sc_mode,
    )
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()
    print(f"{name:15s} OK | kib={enc['raw_bytes']/1024:6.2f} | cols={enc['cols_per_scale']} | sc={sc.mean():.4f}", flush=True)
