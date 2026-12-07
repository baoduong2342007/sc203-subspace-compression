import torch
import torch.nn.functional as F
from sc203_bplus.subspace_codec import fit_pca_spectrum
import run_v9_breakthrough as v9

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = torch.Generator().manual_seed(0)
b0 = F.normalize(torch.randn(10, 784, 768, generator=g), dim=-1)
b1 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
b2 = F.normalize(torch.randn(10, 256, 768, generator=g), dim=-1)
sp0, sp1, sp2 = [fit_pca_spectrum(b, device=dev) for b in (b0, b1, b2)]
bd = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)
be = F.normalize(torch.randn(10, 1536, generator=g), dim=-1)

for name, use_ctx, use_pos, wb, bk in [
    ("pooled_only", False, False, 0.0, 3),
    ("coreset512", True, False, 0.0, 3),
    ("coreset_pos_blur9", True, True, 0.5, 9),
]:
    enc = v9.encode_v9_bank(
        [sp0, sp1, sp2], [sp0, sp1, sp2], [b0, b1, b2], [b0, b1, b2],
        [b0[:4], b1[:4], b2[:4]], [b0[:4], b1[:4], b2[:4]],
        build_deep=bd, build_early=be, cal_deep=bd[:4], cal_early=be[:4],
        scale_weights=(0.20, 0.35, 0.45), alloc_weights=(0.20, 0.35, 0.45),
        use_context=use_ctx, ctx_dims=32, n_centers=512,
        use_qcal=True, use_pos_head=use_pos, pos_weight=0.25, pos_tau=2.5,
        res_mode="sqrt", ctx_weight=0.18, knn_k=1,
        blur_weight=(0.35 if bk > 3 else 0.0), blur_k=bk, blur_sigma=2.0,
        whiten_beta=wb, use_ghead=True, budget_bytes=256 * 1024, device=dev,
    )
    assert enc["feasible"] and enc["raw_bytes"] <= 256 * 1024, (name, enc["raw_bytes"])
    ld = v9.load_v9_bank(enc["payload"], dev, true_bases=enc["true_bases"], compute_diagnostics=True)
    assert not any(d["rank_deficient"] for d in ld["diagnostics"]), ld["diagnostics"]
    sc, mp = v9.score_v9_bank(
        [b0[:3], b1[:3], b2[:3]], [b0[:3], b1[:3], b2[:3]], ld, dev,
        deep_desc=bd[:3], early_desc=be[:3], res_mode="sqrt", ctx_weight=0.18,
        knn_k=1, pos_weight=0.25, pos_tau=2.5, blur_weight=(0.35 if bk > 3 else 0.0),
        blur_k=bk, blur_sigma=2.0, score_mode="ghead",
    )
    assert torch.isfinite(sc).all() and torch.isfinite(mp).all()
    print(f"{name:18s} OK | kib={enc['raw_bytes']/1024:6.2f} | cols={enc['cols_per_scale']} | sc={sc.mean():.4f}", flush=True)
