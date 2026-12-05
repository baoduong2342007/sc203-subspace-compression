"""End-to-end staged VisA FP-reduction ablation pipeline with strict split isolation & memmap caching."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .calibration import ConditionalCalibrator, KMeansRouter
from .detectors import (
    GlobalPCADetector,
    LocalMixturePCADetector,
    StratifiedCoresetKNNDetector,
    score_intra_image_self_reference,
)
from .diagnostics import (
    border_artifact_audit,
    normal_defect_tail_audit,
    route_tail_audit,
    save_fp_comparison_grid,
)
from .features import (
    PILOT_CATEGORIES,
    VISA_CATEGORIES,
    FeatureSpec,
    extract_scale_tokens_memmap,
    infer_category_grid_hws,
    load_dinov2_encoder,
    load_visa_manifest_split,
)
from .metrics import (
    FastAUPROEvaluator,
    evaluate_anomaly_maps,
    upsample_and_fuse_maps,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class CategoryFeatureCache:
    """Disk-backed FP16 memmap cache keyed strictly by (category, FeatureSpec, manifest_sha256)."""

    def __init__(self, cache_root: Path):
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def get_or_extract(
        self,
        split_data: dict,
        spec: FeatureSpec,
        encoder: torch.nn.Module,
        device: torch.device,
        *,
        batch_size_coarse: int = 8,
        batch_size_fine: int = 2,
    ) -> dict:
        cat = split_data["category"]
        key = spec.cache_key(split_data["manifest_sha256"])
        cat_dir = self.cache_root / cat / key
        meta_path = cat_dir / "meta.json"

        grid_hws = infer_category_grid_hws(
            split_data["splits"]["build"]["paths"][0], spec.base_grids, spec.geom_mode
        )

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            tokens: dict[str, list[np.memmap]] = {"build": [], "calibration": [], "test": []}
            ok = True
            for sp_name in ("build", "calibration", "test"):
                for s_idx in range(len(grid_hws)):
                    p = cat_dir / f"{sp_name}_s{s_idx}.fp16"
                    shape = tuple(meta["shapes"][sp_name][s_idx])
                    if not p.exists():
                        ok = False
                        break
                    tokens[sp_name].append(np.memmap(p, dtype=np.float16, mode="r", shape=shape))
                if not ok:
                    break
            if ok:
                return {"tokens": tokens, "grid_hws": [tuple(x) for x in meta["grid_hws"]], "cache_dir": cat_dir}

        cat_dir.mkdir(parents=True, exist_ok=True)
        shapes: dict[str, list[list[int]]] = {"build": [], "calibration": [], "test": []}
        tokens = {"build": [], "calibration": [], "test": []}
        for sp_name in ("build", "calibration", "test"):
            paths = split_data["splits"][sp_name]["paths"]
            for s_idx, g_hw in enumerate(grid_hws):
                bsz = batch_size_coarse if (g_hw[0] * g_hw[1] <= 1024) else batch_size_fine
                mm_path = cat_dir / f"{sp_name}_s{s_idx}.fp16"
                arr = extract_scale_tokens_memmap(
                    paths,
                    encoder,
                    device,
                    grid_hw=g_hw,
                    blocks=spec.blocks,
                    norm_mode=spec.norm_mode,
                    patch_size=spec.patch_size,
                    batch_size=bsz,
                    memmap_path=mm_path,
                )
                shapes[sp_name].append(list(arr.shape))
                # Reopen read-only to prevent accidental mutation
                tokens[sp_name].append(np.memmap(mm_path, dtype=np.float16, mode="r", shape=arr.shape))
                del arr
                _free_gpu()

        meta = {
            "category": cat,
            "cache_key": key,
            "manifest_sha256": split_data["manifest_sha256"],
            "grid_hws": [list(x) for x in grid_hws],
            "shapes": shapes,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return {"tokens": tokens, "grid_hws": grid_hws, "cache_dir": cat_dir}


def _fuse_eval_row(
    *,
    stage: str,
    category: str,
    variant: str,
    spec: FeatureSpec,
    native_test_maps: list[torch.Tensor],
    labels: np.ndarray,
    masks: np.ndarray,
    aupro_ev: FastAUPROEvaluator,
    bank_bytes: int,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    blur_sigma: float = 4.0,
    blur_ksize: int = 3,
    image_pool_k: int = 502,
    extra: dict | None = None,
) -> tuple[dict, torch.Tensor]:
    fused = upsample_and_fuse_maps(
        native_test_maps,
        scale_weights,
        out_size=tuple(masks.shape[-2:]),
        blur_ksize=blur_ksize,
        blur_sigma=blur_sigma,
    )
    met = evaluate_anomaly_maps(labels, masks, fused, image_pool_k=image_pool_k, aupro_evaluator=aupro_ev)
    tail = normal_defect_tail_audit(masks, fused)
    row = {
        "stage": stage,
        "category": category,
        "variant": variant,
        "blocks": "-".join(str(b) for b in spec.blocks),
        "geom": spec.geom_mode,
        "norm": spec.norm_mode,
        "scale_weights": f"{scale_weights[0]:.2f}/{scale_weights[1]:.2f}",
        "blur_sigma": blur_sigma,
        "bank_kib": bank_bytes / 1024.0,
        **met,
        "norm_above_def50_pct": tail["norm_frac_above_def_median_pct"],
        "tail_gap": tail["tail_gap_def50_minus_norm999"],
    }
    if extra:
        row.update(extra)
    return row, fused


def run_stage0_baseline_and_audit(
    *,
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    categories: tuple[str, ...] = PILOT_CATEGORIES,
    encoder: torch.nn.Module | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 0: Baseline SC203 B+ parity + border-ring origin audit + fusion/blur/pooling sweep."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if encoder is None:
        encoder = load_dinov2_encoder("b14", device, max_block=8)
    cache = CategoryFeatureCache(cache_root)
    spec = FeatureSpec(arch="b14", blocks=(5, 6, 7, 8), base_grids=(28, 56), geom_mode="square", norm_mode="raw")

    rows: list[dict] = []
    border_rows: list[dict] = []

    for cat in categories:
        t0 = perf_counter()
        split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
        feat = cache.get_or_extract(split, spec, encoder, device)
        aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)
        good_mask = (split["labels"] == 0)

        native_test: list[torch.Tensor] = []
        bank_bytes = 0
        for s_idx in range(2):
            det = GlobalPCADetector.fit(feat["tokens"]["build"][s_idx], device, ev_threshold=0.99)
            bank_bytes += det.deployed_bytes()
            t_orth, _ = det.score_4d(feat["tokens"]["test"][s_idx], device)
            native_test.append(t_orth)

            # Border audit on NATIVE patch grid (1-patch ring)
            ba_nat = border_artifact_audit(t_orth[good_mask], border_width=1, topk_per_image=20 if s_idx == 0 else 40)
            border_rows.append({"category": cat, "stage_point": f"native_scale{s_idx}", **ba_nat})

        # Border audit after upsample only, upsample+blur, and fused
        up_fine = upsample_and_fuse_maps([native_test[1]], [1.0], blur_sigma=0.0)
        up_fine_blur = upsample_and_fuse_maps([native_test[1]], [1.0], blur_sigma=4.0, blur_ksize=3)
        fused_base = upsample_and_fuse_maps(native_test, (0.4, 0.6), blur_sigma=4.0, blur_ksize=3)
        for sp_name, mp in [
            ("upsampled_784_noblur", up_fine),
            ("upsampled_784_blur", up_fine_blur),
            ("fused_04_06_blur", fused_base),
        ]:
            ba = border_artifact_audit(mp[good_mask], border_width=16, topk_per_image=100)
            border_rows.append({"category": cat, "stage_point": sp_name, **ba})

        # Fusion & blur sweep directly from cached native maps (zero recompute!)
        for v_name, sw, b_sig in [
            ("S0_baseline_04_06_blur", (0.4, 0.6), 4.0),
            ("S0_baseline_04_06_noblur", (0.4, 0.6), 0.0),
            ("S0_baseline_02_08_blur", (0.2, 0.8), 4.0),
            ("S0_baseline_784only_blur", (0.0, 1.0), 4.0),
            ("S0_baseline_784only_noblur", (0.0, 1.0), 0.0),
        ]:
            row, _ = _fuse_eval_row(
                stage="Stage0",
                category=cat,
                variant=v_name,
                spec=spec,
                native_test_maps=native_test,
                labels=split["labels"],
                masks=split["masks"],
                aupro_ev=aupro_ev,
                bank_bytes=bank_bytes,
                scale_weights=sw,
                blur_sigma=b_sig,
                image_pool_k=100,
                extra={"elapsed_s": round(perf_counter() - t0, 2)},
            )
            rows.append(row)
        print(f"[Stage0] {cat} done in {perf_counter()-t0:.1f}s | base AP={rows[-5]['pixel_ap_pct']:.2f}% | AUPRO5={rows[-5]['aupro_05_pct']:.2f}% | I-AUC(top100)={rows[-5]['image_auroc_pct']:.2f}% | FPR95={rows[-5]['fpr_at_95tpr_pct']:.1f}%")
        _free_gpu()

    if own_enc:
        del encoder
        _free_gpu()

    df = pd.DataFrame(rows)
    df_border = pd.DataFrame(border_rows)
    df.to_csv(out_dir / "stage0_baseline_sweep.csv", index=False)
    df_border.to_csv(out_dir / "stage0_border_audit.csv", index=False)
    return df, df_border


def run_stage1_calibration_vs_local_pca(
    *,
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    categories: tuple[str, ...] = PILOT_CATEGORIES,
    spec: FeatureSpec | None = None,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    blur_sigma: float = 4.0,
    encoder: torch.nn.Module | None = None,
    save_visuals: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1 (Decisive Gate): Separate conditional calibration gain from local PCA, soft routing, parallel & whitening."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = spec or FeatureSpec(arch="b14", blocks=(5, 6, 7, 8), base_grids=(28, 56), geom_mode="square", norm_mode="raw")
    own_enc = encoder is None
    if encoder is None:
        encoder = load_dinov2_encoder(spec.arch, device, max_block=max(spec.blocks))
    cache = CategoryFeatureCache(cache_root)

    rows: list[dict] = []
    spectrum_rows: list[dict] = []

    for cat in categories:
        t0 = perf_counter()
        split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
        feat = cache.get_or_extract(split, spec, encoder, device)
        aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)
        labels, masks = split["labels"], split["masks"]

        # Fit shared Global PCA, K=16 Router, K=32 Router, Context-3x3 K=16 Router, and Local PCA K=16 per scale
        g_dets, r16s, r32s, r16_ctxs, loc16s = [], [], [], [], []
        g_cal_o, g_cal_p, g_tst_o, g_tst_p = [], [], [], []
        g_cal_w, g_tst_w, g_cal_rel, g_tst_rel = [], [], [], []
        r16_cal_h, r16_tst_h, r16_cal_s, r16_cal_sw, r16_tst_s, r16_tst_sw = [], [], [], [], [], []
        r32_cal_h, r32_tst_h = [], []
        rctx_cal_h, rctx_tst_h = [], []
        l16_cal_o, l16_cal_p, l16_tst_o, l16_tst_p = [], [], [], []
        l16_cal_so, l16_tst_so = [], []

        for s_idx in range(2):
            bt = feat["tokens"]["build"][s_idx]
            ct = feat["tokens"]["calibration"][s_idx]
            tt = feat["tokens"]["test"][s_idx]

            g_det = GlobalPCADetector.fit(bt, device, ev_threshold=0.99)
            r16 = KMeansRouter.fit(bt, device, num_clusters=16, seed=0)
            r32 = KMeansRouter.fit(bt, device, num_clusters=32, seed=0)
            rctx = KMeansRouter.fit(bt, device, num_clusters=16, seed=0, use_context_routing=True, context_ksize=3)
            loc16 = LocalMixturePCADetector.fit(bt, r16, g_det.head, device, ev_threshold=0.99)

            for hs in loc16.head_summary():
                spectrum_rows.append({"category": cat, "scale": s_idx, "median_max_w": r16.median_max_weight, **hs})

            g_dets.append(g_det); r16s.append(r16); r32s.append(r32); r16_ctxs.append(rctx); loc16s.append(loc16)

            # Global scores (plain, whitened, relative) + parallel energy
            co, cp = g_det.score_4d(ct, device, score_mode="plain")
            to, tp = g_det.score_4d(tt, device, score_mode="plain")
            cw, _ = g_det.score_4d(ct, device, score_mode="whitened", whiten_rho=0.10)
            tw, _ = g_det.score_4d(tt, device, score_mode="whitened", whiten_rho=0.10)
            crel, _ = g_det.score_4d(ct, device, score_mode="relative")
            trel, _ = g_det.score_4d(tt, device, score_mode="relative")
            g_cal_o.append(co); g_cal_p.append(cp); g_tst_o.append(to); g_tst_p.append(tp)
            g_cal_w.append(cw); g_tst_w.append(tw); g_cal_rel.append(crel); g_tst_rel.append(trel)

            # Routing indices (hard + soft top-3)
            rc16, wc16 = loc16.route_4d(ct, device, top_m=3)
            rt16, wt16 = loc16.route_4d(tt, device, top_m=3)
            r16_cal_h.append(rc16[..., 0]); r16_tst_h.append(rt16[..., 0])
            r16_cal_s.append(rc16); r16_cal_sw.append(wc16); r16_tst_s.append(rt16); r16_tst_sw.append(wt16)

            loc32_dummy = LocalMixturePCADetector(r32, g_det.head, [None] * 32)
            rc32, _ = loc32_dummy.route_4d(ct, device, top_m=1)
            rt32, _ = loc32_dummy.route_4d(tt, device, top_m=1)
            r32_cal_h.append(rc32[..., 0]); r32_tst_h.append(rt32[..., 0])

            loc_ctx_dummy = LocalMixturePCADetector(rctx, g_det.head, [None] * 16)
            rc_ctx, _ = loc_ctx_dummy.route_4d(ct, device, top_m=1)
            rt_ctx, _ = loc_ctx_dummy.route_4d(tt, device, top_m=1)
            rctx_cal_h.append(rc_ctx[..., 0]); rctx_tst_h.append(rt_ctx[..., 0])

            # Local PCA hard + soft multi-head scores
            lo_c, lp_c, _ = loc16.score_4d_hard(ct, device)
            lo_t, lp_t, _ = loc16.score_4d_hard(tt, device)
            l16_cal_o.append(lo_c); l16_cal_p.append(lp_c); l16_tst_o.append(lo_t); l16_tst_p.append(lp_t)

            lso_c, _, _, _ = loc16.score_4d_soft_multihead(ct, device, top_m=3)
            lso_t, _, _, _ = loc16.score_4d_soft_multihead(tt, device, top_m=3)
            l16_cal_so.append(lso_c); l16_tst_so.append(lso_t)

        saved_visual_maps: dict[str, np.ndarray] = {}
        g_bytes = sum(d.deployed_bytes() for d in g_dets)
        r16_bytes = sum(r.deployed_bytes() for r in r16s)
        r32_bytes = sum(r.deployed_bytes() for r in r32s)
        rctx_bytes = sum(r.deployed_bytes() for r in r16_ctxs)
        loc16_bytes = sum(d.deployed_bytes() for d in loc16s)

        def _record(vname: str, maps_per_scale: list[torch.Tensor], b_bytes: int, *, save_vis: bool = False):
            row, fused = _fuse_eval_row(
                stage="Stage1",
                category=cat,
                variant=vname,
                spec=spec,
                native_test_maps=maps_per_scale,
                labels=labels,
                masks=masks,
                aupro_ev=aupro_ev,
                bank_bytes=b_bytes,
                scale_weights=scale_weights,
                blur_sigma=blur_sigma,
            )
            rows.append(row)
            if save_vis:
                saved_visual_maps[vname] = fused.detach().cpu().numpy()

        # 1. Control: Global raw
        _record("S1_01_global_raw", g_tst_o, g_bytes, save_vis=True)

        # 2. Global + Hard Conditional Calibration (IQR, Upper95, Survival, BorderSplit, K=32, Context-3x3)
        for vname, mode, use_border, use_k32, use_ctx in [
            ("S1_02_global_cal_hard_iqr", "iqr", False, False, False),
            ("S1_03_global_cal_hard_upper95", "upper95", False, False, False),
            ("S1_04_global_cal_hard_survival", "survival", False, False, False),
            ("S1_05_global_cal_border_upper95", "upper95", True, False, False),
            ("S1_06_global_cal_K32_upper95", "upper95", False, True, False),
            ("S1_07_global_cal_ctx3x3_upper95", "upper95", False, False, True),
        ]:
            t_maps = []
            cal_b = 0
            for s in range(2):
                rc = r32_cal_h[s] if use_k32 else (rctx_cal_h[s] if use_ctx else r16_cal_h[s])
                rt = r32_tst_h[s] if use_k32 else (rctx_tst_h[s] if use_ctx else r16_tst_h[s])
                nr = 32 if use_k32 else 16
                cal = ConditionalCalibrator.fit_hard(
                    g_cal_o[s].cpu().numpy(), rc.cpu().numpy(), num_routes=nr, mode=mode, split_border_ring=use_border
                )
                cal_b += cal.deployed_bytes()
                t_maps.append(cal.transform_hard(g_tst_o[s], rt))
            rb = r32_bytes if use_k32 else (rctx_bytes if use_ctx else r16_bytes)
            _record(vname, t_maps, g_bytes + rb + cal_b, save_vis=(vname in ("S1_03_global_cal_hard_upper95", "S1_06_global_cal_K32_upper95")))

        # 3. Global + Soft Top-3 Upper95 Calibration
        t_maps_soft_g, cal_b_sg = [], 0
        for s in range(2):
            m_soft = r16_cal_s[s].shape[-1]
            c_rep = g_cal_o[s].unsqueeze(-1).expand(-1, -1, -1, m_soft)
            t_rep = g_tst_o[s].unsqueeze(-1).expand(-1, -1, -1, m_soft)
            cal = ConditionalCalibrator.fit_soft_multihead(
                c_rep.cpu().numpy(), r16_cal_s[s].cpu().numpy(), r16_cal_sw[s].cpu().numpy(), num_routes=16, mode="upper95"
            )
            cal_b_sg += cal.deployed_bytes()
            t_maps_soft_g.append(cal.transform_soft_multihead(t_rep, r16_tst_s[s], r16_tst_sw[s]))
        _record("S1_08_global_cal_soft_upper95", t_maps_soft_g, g_bytes + r16_bytes + cal_b_sg)

        # 4. Global + Parallel Term (beta=0.25), Whitened Minor, Relative Energy (all under hard upper95)
        t_gp, cal_gp = [], 0
        for s in range(2):
            cal_o = ConditionalCalibrator.fit_hard(g_cal_o[s].cpu().numpy(), r16_cal_h[s].cpu().numpy(), num_routes=16, mode="upper95")
            cal_p = ConditionalCalibrator.fit_hard(g_cal_p[s].cpu().numpy(), r16_cal_h[s].cpu().numpy(), num_routes=16, mode="upper95")
            cal_gp += cal_o.deployed_bytes() + cal_p.deployed_bytes()
            t_gp.append(cal_o.transform_hard(g_tst_o[s], r16_tst_h[s]) + 0.25 * cal_p.transform_hard(g_tst_p[s], r16_tst_h[s]))
        _record("S1_09_global_cal_upper95_para025", t_gp, g_bytes + r16_bytes + cal_gp)

        for vname, c_list, t_list, inc_ev in [
            ("S1_10_global_whitened_cal_upper95", g_cal_w, g_tst_w, True),
            ("S1_11_global_relative_cal_upper95", g_cal_rel, g_tst_rel, False),
        ]:
            t_maps, cal_b = [], 0
            for s in range(2):
                cal = ConditionalCalibrator.fit_hard(c_list[s].cpu().numpy(), r16_cal_h[s].cpu().numpy(), num_routes=16, mode="upper95")
                cal_b += cal.deployed_bytes()
                t_maps.append(cal.transform_hard(t_list[s], r16_tst_h[s]))
            gb = sum(d.deployed_bytes(include_evals=inc_ev) for d in g_dets)
            _record(vname, t_maps, gb + r16_bytes + cal_b)

        # 5. Local Mixture PCA K=16 (raw, hard IQR, hard upper95, soft multi-head upper95, hard upper95 + parallel 0.25)
        _record("S1_12_local16_raw", l16_tst_o, loc16_bytes)

        for vname, mode in [
            ("S1_13_local16_cal_hard_iqr", "iqr"),
            ("S1_14_local16_cal_hard_upper95", "upper95"),
        ]:
            t_maps, cal_b = [], 0
            for s in range(2):
                cal = ConditionalCalibrator.fit_hard(l16_cal_o[s].cpu().numpy(), r16_cal_h[s].cpu().numpy(), num_routes=16, mode=mode)
                cal_b += cal.deployed_bytes()
                t_maps.append(cal.transform_hard(l16_tst_o[s], r16_tst_h[s]))
            _record(vname, t_maps, loc16_bytes + cal_b, save_vis=(mode == "upper95"))

        t_lsoft, cal_ls = [], 0
        for s in range(2):
            cal = ConditionalCalibrator.fit_soft_multihead(
                l16_cal_so[s].cpu().numpy(), r16_cal_s[s].cpu().numpy(), r16_cal_sw[s].cpu().numpy(), num_routes=16, mode="upper95"
            )
            cal_ls += cal.deployed_bytes()
            t_lsoft.append(cal.transform_soft_multihead(l16_tst_so[s], r16_tst_s[s], r16_tst_sw[s]))
        _record("S1_15_local16_cal_soft_upper95", t_lsoft, loc16_bytes + cal_ls, save_vis=True)

        t_lp, cal_lp = [], 0
        for s in range(2):
            cal_o = ConditionalCalibrator.fit_hard(l16_cal_o[s].cpu().numpy(), r16_cal_h[s].cpu().numpy(), num_routes=16, mode="upper95")
            cal_p = ConditionalCalibrator.fit_hard(l16_cal_p[s].cpu().numpy(), r16_cal_h[s].cpu().numpy(), num_routes=16, mode="upper95")
            cal_lp += cal_o.deployed_bytes() + cal_p.deployed_bytes()
            t_lp.append(cal_o.transform_hard(l16_tst_o[s], r16_tst_h[s]) + 0.25 * cal_p.transform_hard(l16_tst_p[s], r16_tst_h[s]))
        _record("S1_16_local16_cal_upper95_para025", t_lp, loc16_bytes + cal_lp)

        if save_visuals and saved_visual_maps:
            save_fp_comparison_grid(
                out_dir / f"stage1_compare_{cat}.png",
                category=cat,
                image_paths=split["splits"]["test"]["paths"],
                masks=masks,
                labels=labels,
                named_maps=saved_visual_maps,
                baseline_name="S1_01_global_raw",
            )

        cat_df = pd.DataFrame([r for r in rows if r["category"] == cat])
        best = cat_df.sort_values("pixel_ap_pct", ascending=False).iloc[0]
        base = cat_df[cat_df["variant"] == "S1_01_global_raw"].iloc[0]
        print(
            f"[Stage1] {cat} ({perf_counter()-t0:.1f}s) | raw AP={base['pixel_ap_pct']:.2f}% -> best={best['variant']} "
            f"AP={best['pixel_ap_pct']:.2f}% | AUPRO5={best['aupro_05_pct']:.2f}% | I-AUC={best['image_auroc_pct']:.2f}% | FPR95={best['fpr_at_95tpr_pct']:.1f}%"
        )
        _free_gpu()

    if own_enc:
        del encoder
        _free_gpu()

    df = pd.DataFrame(rows)
    df_spec = pd.DataFrame(spectrum_rows)
    df.to_csv(out_dir / "stage1_calibration_vs_local_pca.csv", index=False)
    df_spec.to_csv(out_dir / "stage1_local_spectra.csv", index=False)
    return df, df_spec


def run_stage2_features_and_geometry(
    *,
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    categories: tuple[str, ...] = PILOT_CATEGORIES,
    encoder: torch.nn.Module | None = None,
) -> pd.DataFrame:
    """Stage 2: Isolate feature normalization (raw -> block_ln -> block_ln_l2), blocks (5..8 vs 5..9), & aspect geometry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_enc = encoder is None
    if encoder is None:
        encoder = load_dinov2_encoder("b14", device, max_block=9)
    cache = CategoryFeatureCache(cache_root)

    specs_to_test = [
        ("F0_raw_b58_sq", FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "square", "raw")),
        ("F1_ln_b58_sq", FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "square", "block_ln")),
        ("F2_ln_l2_b58_sq", FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "square", "block_ln_l2")),
        ("F3_ln_l2_b59_sq", FeatureSpec("b14", (5, 6, 7, 8, 9), (28, 56), "square", "block_ln_l2")),
        ("F4_ln_l2_b58_aspect", FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "aspect", "block_ln_l2")),
    ]

    rows: list[dict] = []
    for tag, spec in specs_to_test:
        for cat in categories:
            t0 = perf_counter()
            split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
            feat = cache.get_or_extract(split, spec, encoder, device)
            aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)

            t_raw, t_gcal, t_lcal = [], [], []
            b_raw, b_gcal, b_lcal = 0, 0, 0
            for s in range(2):
                bt, ct, tt = feat["tokens"]["build"][s], feat["tokens"]["calibration"][s], feat["tokens"]["test"][s]
                g_det = GlobalPCADetector.fit(bt, device, ev_threshold=0.99)
                r16 = KMeansRouter.fit(bt, device, num_clusters=16, seed=0)
                loc16 = LocalMixturePCADetector.fit(bt, r16, g_det.head, device, ev_threshold=0.99)

                co, _ = g_det.score_4d(ct, device)
                to, _ = g_det.score_4d(tt, device)
                rc, _ = loc16.route_4d(ct, device, top_m=1)
                rt, _ = loc16.route_4d(tt, device, top_m=1)
                rc, rt = rc[..., 0], rt[..., 0]

                cal_g = ConditionalCalibrator.fit_hard(co.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
                t_raw.append(to)
                t_gcal.append(cal_g.transform_hard(to, rt))
                b_raw += g_det.deployed_bytes()
                b_gcal += g_det.deployed_bytes() + r16.deployed_bytes() + cal_g.deployed_bytes()

                lo_c, _, _ = loc16.score_4d_hard(ct, device)
                lo_t, _, _ = loc16.score_4d_hard(tt, device)
                cal_l = ConditionalCalibrator.fit_hard(lo_c.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
                t_lcal.append(cal_l.transform_hard(lo_t, rt))
                b_lcal += loc16.deployed_bytes() + cal_l.deployed_bytes()

            for hname, tmaps, bbytes, sw in [
                (f"{tag}__global_raw", t_raw, b_raw, (0.4, 0.6)),
                (f"{tag}__global_cal95", t_gcal, b_gcal, (0.4, 0.6)),
                (f"{tag}__global_cal95_02_08", t_gcal, b_gcal, (0.2, 0.8)),
                (f"{tag}__local16_cal95", t_lcal, b_lcal, (0.4, 0.6)),
            ]:
                row, _ = _fuse_eval_row(
                    stage="Stage2",
                    category=cat,
                    variant=hname,
                    spec=spec,
                    native_test_maps=tmaps,
                    labels=split["labels"],
                    masks=split["masks"],
                    aupro_ev=aupro_ev,
                    bank_bytes=bbytes,
                    scale_weights=sw,
                )
                rows.append(row)
            print(f"[Stage2] {tag} / {cat} ({perf_counter()-t0:.1f}s) | g_cal AP={rows[-3]['pixel_ap_pct']:.2f}% | loc_cal AP={rows[-1]['pixel_ap_pct']:.2f}%")
            _free_gpu()

    if own_enc:
        del encoder
        _free_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage2_features_geometry.csv", index=False)
    return df


def run_stage3_coreset_and_hybrid(
    *,
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    spec: FeatureSpec | None = None,
    categories: tuple[str, ...] = PILOT_CATEGORIES,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    blur_sigma: float = 4.0,
    encoder: torch.nn.Module | None = None,
    save_visuals: bool = True,
) -> pd.DataFrame:
    """Stage 3: Stratified INT8 Greedy Coreset kNN (M=2048 & 4096, 1-NN & 3-NN) + Conditional Cal + Hybrid + Intra-Image."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = spec or FeatureSpec(arch="b14", blocks=(5, 6, 7, 8), base_grids=(28, 56), geom_mode="square", norm_mode="block_ln_l2")
    own_enc = encoder is None
    if encoder is None:
        encoder = load_dinov2_encoder(spec.arch, device, max_block=max(spec.blocks))
    cache = CategoryFeatureCache(cache_root)

    rows: list[dict] = []
    for cat in categories:
        t0 = perf_counter()
        split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
        feat = cache.get_or_extract(split, spec, encoder, device)
        aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)
        labels, masks = split["labels"], split["masks"]

        # Fit per scale: Global PCA, K=16 router, Local PCA K=16, and Stratified Coreset M=4096
        g_cal_z, l_cal_z = [], []
        knn2k_1_raw, knn2k_3_raw, knn2k_1_cal, knn2k_3_cal = [], [], [], []
        knn4k_1_raw, knn4k_3_raw, knn4k_1_cal, knn4k_3_cal = [], [], [], []
        intra_cal_maps = []
        b_gcal = b_lcal = b_k2_raw = b_k4_raw = b_r16 = b_cal_only = 0

        for s in range(2):
            bt, ct, tt = feat["tokens"]["build"][s], feat["tokens"]["calibration"][s], feat["tokens"]["test"][s]
            g_det = GlobalPCADetector.fit(bt, device, ev_threshold=0.99)
            r16 = KMeansRouter.fit(bt, device, num_clusters=16, seed=0)
            loc16 = LocalMixturePCADetector.fit(bt, r16, g_det.head, device, ev_threshold=0.99)
            coreset = StratifiedCoresetKNNDetector.fit(bt, r16, device, coreset_size=4096, max_candidates=65536, proj_dim=64, seed=0)

            rc, _ = loc16.route_4d(ct, device, top_m=1)
            rt, _ = loc16.route_4d(tt, device, top_m=1)
            rc, rt = rc[..., 0], rt[..., 0]

            # Global PCA calibrated
            go_c, _ = g_det.score_4d(ct, device)
            go_t, _ = g_det.score_4d(tt, device)
            cal_g = ConditionalCalibrator.fit_hard(go_c.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
            g_cal_z.append(cal_g.transform_hard(go_t, rt))

            # Local PCA calibrated
            lo_c, _, _ = loc16.score_4d_hard(ct, device)
            lo_t, _, _ = loc16.score_4d_hard(tt, device)
            cal_l = ConditionalCalibrator.fit_hard(lo_c.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
            l_cal_z.append(cal_l.transform_hard(lo_t, rt))

            # Nested Coreset M=2048 & M=4096 (1-NN & 3-NN)
            for m_lim, r1_out, r3_out, c1_out, c3_out in [
                (2048, knn2k_1_raw, knn2k_3_raw, knn2k_1_cal, knn2k_3_cal),
                (4096, knn4k_1_raw, knn4k_3_raw, knn4k_1_cal, knn4k_3_cal),
            ]:
                kc = coreset.score_4d(ct, device, k_neighbors=(1, 3), m_limit=m_lim)
                kt = coreset.score_4d(tt, device, k_neighbors=(1, 3), m_limit=m_lim)
                r1_out.append(kt[1]); r3_out.append(kt[3])
                cal_1 = ConditionalCalibrator.fit_hard(kc[1].cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
                cal_3 = ConditionalCalibrator.fit_hard(kc[3].cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
                c1_out.append(cal_1.transform_hard(kt[1], rt))
                c3_out.append(cal_3.transform_hard(kt[3], rt))

            # Intra-image self-reference (calibrated by route on cal-good images)
            ic = score_intra_image_self_reference(ct, device, exclude_radius=2, k_neighbors=3)
            it = score_intra_image_self_reference(tt, device, exclude_radius=2, k_neighbors=3)
            cal_i = ConditionalCalibrator.fit_hard(ic.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
            intra_cal_maps.append(cal_i.transform_hard(it, rt))

            b_r16 += r16.deployed_bytes()
            b_cal_only += cal_g.deployed_bytes()
            b_gcal += g_det.deployed_bytes() + r16.deployed_bytes() + cal_g.deployed_bytes()
            b_lcal += loc16.deployed_bytes() + cal_l.deployed_bytes()
            b_k2_raw += coreset.deployed_bytes(2048)
            b_k4_raw += coreset.deployed_bytes(4096)

        # Build hybrids
        hyb_g_k2 = [0.5 * g_cal_z[s] + 0.5 * knn2k_1_cal[s] for s in range(2)]
        hyb_g_k4 = [0.5 * g_cal_z[s] + 0.5 * knn4k_1_cal[s] for s in range(2)]
        hyb_l_k4 = [0.5 * l_cal_z[s] + 0.5 * knn4k_1_cal[s] for s in range(2)]
        hyb_g_k4_intra = [0.8 * hyb_g_k4[s] + 0.2 * intra_cal_maps[s] for s in range(2)]
        hyb_g_intra = [0.8 * g_cal_z[s] + 0.2 * intra_cal_maps[s] for s in range(2)]

        vis_maps: dict[str, np.ndarray] = {}
        candidates = [
            ("S3_01_global_cal95", g_cal_z, b_gcal, True),
            ("S3_02_local16_cal95", l_cal_z, b_lcal, False),
            ("S3_03_coreset2k_1nn_raw", knn2k_1_raw, b_k2_raw, False),
            ("S3_04_coreset2k_3nn_raw", knn2k_3_raw, b_k2_raw, False),
            ("S3_05_coreset2k_1nn_cal95", knn2k_1_cal, b_k2_raw + b_r16 + b_cal_only, False),
            ("S3_06_coreset2k_3nn_cal95", knn2k_3_cal, b_k2_raw + b_r16 + b_cal_only, False),
            ("S3_07_coreset4k_1nn_raw", knn4k_1_raw, b_k4_raw, True),
            ("S3_08_coreset4k_3nn_raw", knn4k_3_raw, b_k4_raw, False),
            ("S3_09_coreset4k_1nn_cal95", knn4k_1_cal, b_k4_raw + b_r16 + b_cal_only, True),
            ("S3_10_coreset4k_3nn_cal95", knn4k_3_cal, b_k4_raw + b_r16 + b_cal_only, False),
            ("S3_11_hybrid_global_k2k", hyb_g_k2, b_gcal + b_k2_raw + b_cal_only, False),
            ("S3_12_hybrid_global_k4k", hyb_g_k4, b_gcal + b_k4_raw + b_cal_only, True),
            ("S3_13_hybrid_local16_k4k", hyb_l_k4, b_lcal + b_k4_raw + b_cal_only, False),
            ("S3_14_global_cal_plus_intra", hyb_g_intra, b_gcal + b_cal_only, False),
            ("S3_15_hybrid_g_k4k_plus_intra", hyb_g_k4_intra, b_gcal + b_k4_raw + 2 * b_cal_only, False),
        ]

        for vname, mlist, bbytes, keep_vis in candidates:
            row, fused = _fuse_eval_row(
                stage="Stage3",
                category=cat,
                variant=vname,
                spec=spec,
                native_test_maps=mlist,
                labels=labels,
                masks=masks,
                aupro_ev=aupro_ev,
                bank_bytes=bbytes,
                scale_weights=scale_weights,
                blur_sigma=blur_sigma,
            )
            rows.append(row)
            if keep_vis:
                vis_maps[vname] = fused.detach().cpu().numpy()

        if save_visuals and vis_maps:
            save_fp_comparison_grid(
                out_dir / f"stage3_compare_{cat}.png",
                category=cat,
                image_paths=split["splits"]["test"]["paths"],
                masks=masks,
                labels=labels,
                named_maps=vis_maps,
                baseline_name="S3_01_global_cal95",
            )

        cat_df = pd.DataFrame([r for r in rows if r["category"] == cat])
        best = cat_df.sort_values("pixel_ap_pct", ascending=False).iloc[0]
        print(
            f"[Stage3] {cat} ({perf_counter()-t0:.1f}s) | best={best['variant']} AP={best['pixel_ap_pct']:.2f}% | "
            f"AUPRO5={best['aupro_05_pct']:.2f}% | I-AUC={best['image_auroc_pct']:.2f}% | FPR95={best['fpr_at_95tpr_pct']:.1f}% | KiB={best['bank_kib']:.0f}"
        )
        _free_gpu()

    if own_enc:
        del encoder
        _free_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage3_coreset_and_hybrid.csv", index=False)
    return df


def run_stage4_full_visa12(
    *,
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    upgraded_spec: FeatureSpec | None = None,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    blur_sigma: float = 4.0,
    coreset_size: int = 4096,
    knn_k: int = 1,
    encoder: torch.nn.Module | None = None,
    save_visuals: bool = True,
) -> pd.DataFrame:
    """Stage 4: Frozen full 12-class VisA evaluation comparing Baseline vs Compact Calibrated Subspace vs Coreset vs Hybrid.

    Explicitly tags `is_pilot` (4 dev classes vs 8 held-out non-pilot classes) to report unbiased non-pilot macro!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_spec = FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "square", "raw")
    up_spec = upgraded_spec or FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "square", "block_ln_l2")
    own_enc = encoder is None
    if encoder is None:
        encoder = load_dinov2_encoder(up_spec.arch, device, max_block=max(*base_spec.blocks, *up_spec.blocks))
    cache = CategoryFeatureCache(cache_root)

    rows: list[dict] = []
    for cat in VISA_CATEGORIES:
        t0 = perf_counter()
        split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
        aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)
        labels, masks = split["labels"], split["masks"]
        is_pilot = int(cat in PILOT_CATEGORIES)

        # 1. Exact SC203 B+ Baseline (raw, blocks 5..8, top502 mtop1p + top100)
        f_base = cache.get_or_extract(split, base_spec, encoder, device)
        b_maps, b_bytes = [], 0
        for s in range(2):
            gd = GlobalPCADetector.fit(f_base["tokens"]["build"][s], device, ev_threshold=0.99)
            b_bytes += gd.deployed_bytes()
            to, _ = gd.score_4d(f_base["tokens"]["test"][s], device)
            b_maps.append(to)

        r_base, fused_base = _fuse_eval_row(
            stage="Stage4_Full12",
            category=cat,
            variant="0_Baseline_SC203_Bplus",
            spec=base_spec,
            native_test_maps=b_maps,
            labels=labels,
            masks=masks,
            aupro_ev=aupro_ev,
            bank_bytes=b_bytes,
            scale_weights=(0.4, 0.6),
            blur_sigma=4.0,
            image_pool_k=502,
            extra={"is_pilot": is_pilot},
        )
        rows.append(r_base)

        # 2. Upgraded feature track: Global Cal95, Local16 Cal95, Coreset Cal95, Hybrid Global+Coreset
        f_up = f_base if up_spec == base_spec else cache.get_or_extract(split, up_spec, encoder, device)
        g_cal_m, l_cal_m, k_raw_m, k_cal_m = [], [], [], []
        bytes_g = bytes_l = bytes_kr = bytes_kc = bytes_hyb = 0
        for s in range(2):
            bt, ct, tt = f_up["tokens"]["build"][s], f_up["tokens"]["calibration"][s], f_up["tokens"]["test"][s]
            gd = GlobalPCADetector.fit(bt, device, ev_threshold=0.99)
            r16 = KMeansRouter.fit(bt, device, num_clusters=16, seed=0)
            loc16 = LocalMixturePCADetector.fit(bt, r16, gd.head, device, ev_threshold=0.99)
            cs = StratifiedCoresetKNNDetector.fit(bt, r16, device, coreset_size=coreset_size, max_candidates=65536, proj_dim=64, seed=0)

            rc, _ = loc16.route_4d(ct, device, top_m=1)
            rt, _ = loc16.route_4d(tt, device, top_m=1)
            rc, rt = rc[..., 0], rt[..., 0]

            go_c, _ = gd.score_4d(ct, device)
            go_t, _ = gd.score_4d(tt, device)
            cal_g = ConditionalCalibrator.fit_hard(go_c.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
            g_cal_m.append(cal_g.transform_hard(go_t, rt))

            lo_c, _, _ = loc16.score_4d_hard(ct, device)
            lo_t, _, _ = loc16.score_4d_hard(tt, device)
            cal_l = ConditionalCalibrator.fit_hard(lo_c.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
            l_cal_m.append(cal_l.transform_hard(lo_t, rt))

            kc = cs.score_4d(ct, device, k_neighbors=(knn_k,))[knn_k]
            kt = cs.score_4d(tt, device, k_neighbors=(knn_k,))[knn_k]
            cal_k = ConditionalCalibrator.fit_hard(kc.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
            k_raw_m.append(kt)
            k_cal_m.append(cal_k.transform_hard(kt, rt))

            bytes_g += gd.deployed_bytes() + r16.deployed_bytes() + cal_g.deployed_bytes()
            bytes_l += loc16.deployed_bytes() + cal_l.deployed_bytes()
            bytes_kr += cs.deployed_bytes()
            bytes_kc += cs.deployed_bytes() + r16.deployed_bytes() + cal_k.deployed_bytes()
            bytes_hyb += gd.deployed_bytes() + cs.deployed_bytes() + r16.deployed_bytes() + cal_g.deployed_bytes() + cal_k.deployed_bytes()

        hyb_m = [0.5 * g_cal_m[s] + 0.5 * k_cal_m[s] for s in range(2)]
        vis_maps = {"0_Baseline_B+": fused_base.detach().cpu().numpy()}

        for vname, mlist, bbytes, vis_key in [
            ("1_Compact_GlobalCal95", g_cal_m, bytes_g, "1_GlobalCal95"),
            ("2_Local16_Cal95", l_cal_m, bytes_l, "2_Local16Cal95"),
            (f"3_Coreset{coreset_size}_{knn_k}NN_Raw", k_raw_m, bytes_kr, None),
            (f"4_Coreset{coreset_size}_{knn_k}NN_Cal95", k_cal_m, bytes_kc, f"4_CoresetCal95"),
            (f"5_Hybrid_Global_Coreset{coreset_size}", hyb_m, bytes_hyb, "5_Hybrid"),
        ]:
            r, fused = _fuse_eval_row(
                stage="Stage4_Full12",
                category=cat,
                variant=vname,
                spec=up_spec,
                native_test_maps=mlist,
                labels=labels,
                masks=masks,
                aupro_ev=aupro_ev,
                bank_bytes=bbytes,
                scale_weights=scale_weights,
                blur_sigma=blur_sigma,
                image_pool_k=100,
                extra={"is_pilot": is_pilot},
            )
            rows.append(r)
            if vis_key is not None:
                vis_maps[vis_key] = fused.detach().cpu().numpy()

        if save_visuals:
            save_fp_comparison_grid(
                out_dir / "visuals" / f"visa_{cat}_compare.png",
                category=cat,
                image_paths=split["splits"]["test"]["paths"],
                masks=masks,
                labels=labels,
                named_maps=vis_maps,
                baseline_name="0_Baseline_B+",
            )

        print(
            f"[Stage4] {cat:11s} ({perf_counter()-t0:.1f}s) | Base AP={rows[-6]['pixel_ap_pct']:.2f}% -> "
            f"GCal={rows[-5]['pixel_ap_pct']:.2f}% | Loc={rows[-4]['pixel_ap_pct']:.2f}% | "
            f"CSCal={rows[-2]['pixel_ap_pct']:.2f}% | Hyb={rows[-1]['pixel_ap_pct']:.2f}% (FPR95: {rows[-6]['fpr_at_95tpr_pct']:.1f}% -> {rows[-1]['fpr_at_95tpr_pct']:.1f}%)"
        )
        _free_gpu()

    if own_enc:
        del encoder
        _free_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage4_full_visa12.csv", index=False)

    # Save crisp macro summary split by All-12, Pilot-4, and NonPilot-8
    summary_cols = ["pixel_ap_pct", "pixel_f1_max_pct", "aupro_05_pct", "image_auroc_pct", "fpr_at_95tpr_pct", "norm_above_def50_pct", "bank_kib"]
    parts = []
    for subset_name, sub_df in [
        ("ALL_12", df),
        ("PILOT_4", df[df["is_pilot"] == 1]),
        ("NON_PILOT_8", df[df["is_pilot"] == 0]),
    ]:
        g = sub_df.groupby("variant", sort=True)[summary_cols].mean().reset_index()
        g.insert(0, "subset", subset_name)
        parts.append(g)
    summary_df = pd.concat(parts, ignore_index=True)
    summary_df.to_csv(out_dir / "stage4_full_visa12_summary.csv", index=False)
    return df


def run_stage3b_codex_heavy_upgrades(
    *,
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    spec: FeatureSpec | None = None,
    categories: tuple[str, ...] = PILOT_CATEGORIES,
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    encoder: torch.nn.Module | None = None,
    save_visuals: bool = True,
) -> pd.DataFrame:
    """Stage 3B (Codex Heavy VisA Upgrades, zero extra DINOv2 extraction if cached!):

    1. Fair head-to-head: Raw vs 3x3-Pooled Multi-Scale INT8 Coreset kNN at nested M=4096 & M=16384 (1-NN & 3-NN)
       + Held-out Conditional Upper95 Calibration.
    2. Position-Aware Retrieval S_lambda(z, p) = ||z - b_j||^2 + lambda*||p - p_j||^2 on the SAME bank
       (lambda in {0.0, 0.25, 0.50} on PCB classes; appearance-only lambda=0 on unaligned macaroni2/candle).
    3. True Gaussian Smoothing Stress Test from raw native maps: (k=3, sigma=4.0) vs (k=13, sigma=2.0) vs (k=25, sigma=4.0)
       with top502, top100, and max 7x7 contiguous-region image scoring.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = spec or FeatureSpec(arch="b14", blocks=(5, 6, 7, 8), base_grids=(28, 56), geom_mode="square", norm_mode="raw")
    own_enc = encoder is None
    if encoder is None:
        encoder = load_dinov2_encoder(spec.arch, device, max_block=max(spec.blocks))
    cache = CategoryFeatureCache(cache_root)

    rows: list[dict] = []
    for cat in categories:
        t0 = perf_counter()
        split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
        feat = cache.get_or_extract(split, spec, encoder, device)
        aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)
        labels, masks = split["labels"], split["masks"]
        is_pcb = cat.startswith("pcb")

        # Per-scale fit: K=16 router + Raw Coreset (16384) + 3x3-Pooled Coreset (16384)
        raw_maps = {m: {k: [] for k in (1, 3)} for m in (4096, 16384)}
        raw_cal_maps = {m: {k: [] for k in (1, 3)} for m in (4096, 16384)}
        pool_maps = {m: {k: [] for k in (1, 3)} for m in (4096, 16384)}
        pool_cal_maps = {m: {k: [] for k in (1, 3)} for m in (4096, 16384)}
        pos_maps: dict[float, list[torch.Tensor]] = {0.25: [], 0.50: []}
        pos_cal_maps: dict[float, list[torch.Tensor]] = {0.25: [], 0.50: []}

        bytes_cs = {4096: 0, 16384: 0}
        bytes_pos = 0
        bytes_rcal = 0

        for s in range(2):
            bt, ct, tt = feat["tokens"]["build"][s], feat["tokens"]["calibration"][s], feat["tokens"]["test"][s]
            r16 = KMeansRouter.fit(bt, device, num_clusters=16, seed=0)
            g_dummy = GlobalPCADetector.fit(bt, device, ev_threshold=0.99)
            loc_router = LocalMixturePCADetector(r16, g_dummy.head, [None] * 16)
            rc, _ = loc_router.route_4d(ct, device, top_m=1)
            rt, _ = loc_router.route_4d(tt, device, top_m=1)
            rc, rt = rc[..., 0], rt[..., 0]

            sp_sel_w = 0.25 if is_pcb else 0.0
            cs_raw = StratifiedCoresetKNNDetector.fit(
                bt, r16, device, coreset_size=16384, max_candidates=65536, proj_dim=64,
                pool_ksize=1, spatial_weight_in_select=sp_sel_w, seed=0,
            )
            cs_pool = StratifiedCoresetKNNDetector.fit(
                bt, r16, device, coreset_size=16384, max_candidates=65536, proj_dim=64,
                pool_ksize=3, spatial_weight_in_select=sp_sel_w, seed=0,
            )
            bytes_cs[4096] += cs_raw.deployed_bytes(4096)
            bytes_cs[16384] += cs_raw.deployed_bytes(16384)
            bytes_pos += cs_pool.deployed_bytes(16384, include_coords=True)
            bytes_rcal += r16.deployed_bytes() + 16 * 4  # upper95 2*16 fp16

            for cs_obj, m_raw_dict, m_cal_dict in [
                (cs_raw, raw_maps, raw_cal_maps),
                (cs_pool, pool_maps, pool_cal_maps),
            ]:
                for m_lim in (4096, 16384):
                    kc = cs_obj.score_4d(ct, device, k_neighbors=(1, 3), m_limit=m_lim)
                    kt = cs_obj.score_4d(tt, device, k_neighbors=(1, 3), m_limit=m_lim)
                    for k in (1, 3):
                        m_raw_dict[m_lim][k].append(kt[k])
                        cal = ConditionalCalibrator.fit_hard(kc[k].cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
                        m_cal_dict[m_lim][k].append(cal.transform_hard(kt[k], rt))

            if is_pcb:
                for lam in (0.25, 0.50):
                    kc = cs_pool.score_4d(ct, device, k_neighbors=(1,), m_limit=16384, spatial_lambda=lam)[1]
                    kt = cs_pool.score_4d(tt, device, k_neighbors=(1,), m_limit=16384, spatial_lambda=lam)[1]
                    pos_maps[lam].append(kt)
                    cal = ConditionalCalibrator.fit_hard(kc.cpu().numpy(), rc.cpu().numpy(), num_routes=16, mode="upper95")
                    pos_cal_maps[lam].append(cal.transform_hard(kt, rt))

        vis_maps: dict[str, np.ndarray] = {}
        # 1. Raw vs 3x3-Pooled nested 4096 & 16384
        for tag_prefix, m_raw_dict, m_cal_dict in [
            ("RawCS", raw_maps, raw_cal_maps),
            ("Pool3x3CS", pool_maps, pool_cal_maps),
        ]:
            for m_lim in (4096, 16384):
                for k in (1, 3):
                    r1, f1 = _fuse_eval_row(
                        stage="Stage3B", category=cat, variant=f"S3B_{tag_prefix}_{m_lim}_{k}NN_raw",
                        spec=spec, native_test_maps=m_raw_dict[m_lim][k], labels=labels, masks=masks,
                        aupro_ev=aupro_ev, bank_bytes=bytes_cs[m_lim], scale_weights=scale_weights,
                        blur_sigma=4.0, blur_ksize=3, image_pool_k=502,
                    )
                    rows.append(r1)
                    r2, f2 = _fuse_eval_row(
                        stage="Stage3B", category=cat, variant=f"S3B_{tag_prefix}_{m_lim}_{k}NN_cal95",
                        spec=spec, native_test_maps=m_cal_dict[m_lim][k], labels=labels, masks=masks,
                        aupro_ev=aupro_ev, bank_bytes=bytes_cs[m_lim] + bytes_rcal, scale_weights=scale_weights,
                        blur_sigma=4.0, blur_ksize=3, image_pool_k=502,
                    )
                    rows.append(r2)
                    if m_lim == 16384 and k == 1:
                        vis_maps[f"{tag_prefix}_16k_raw"] = f1.detach().cpu().numpy()
                        vis_maps[f"{tag_prefix}_16k_cal95"] = f2.detach().cpu().numpy()

        # 2. Position-Aware PCB Retrieval S_lambda(z, p) on the SAME 3x3 pooled 16k bank
        if is_pcb:
            for lam in (0.25, 0.50):
                r_p, f_p = _fuse_eval_row(
                    stage="Stage3B", category=cat, variant=f"S3B_PosAware_lam{lam:.2f}_16k_1NN_raw",
                    spec=spec, native_test_maps=pos_maps[lam], labels=labels, masks=masks,
                    aupro_ev=aupro_ev, bank_bytes=bytes_pos, scale_weights=scale_weights,
                    blur_sigma=4.0, blur_ksize=3, image_pool_k=502,
                )
                rows.append(r_p)
                r_pc, f_pc = _fuse_eval_row(
                    stage="Stage3B", category=cat, variant=f"S3B_PosAware_lam{lam:.2f}_16k_1NN_cal95",
                    spec=spec, native_test_maps=pos_cal_maps[lam], labels=labels, masks=masks,
                    aupro_ev=aupro_ev, bank_bytes=bytes_pos + bytes_rcal, scale_weights=scale_weights,
                    blur_sigma=4.0, blur_ksize=3, image_pool_k=502,
                )
                rows.append(r_pc)
                if lam == 0.25:
                    vis_maps["PosAware_0.25_cal95"] = f_pc.detach().cpu().numpy()

        # 3. True Gaussian Smoothing Audit on winning Pool3x3 16k 1-NN (raw & cal95)
        for g_tag, bk, bs in [("Gauss_k13_s2", 13, 2.0), ("Gauss_k25_s4", 25, 4.0)]:
            r_g1, _ = _fuse_eval_row(
                stage="Stage3B", category=cat, variant=f"S3B_Pool3x3CS_16384_1NN_raw_{g_tag}",
                spec=spec, native_test_maps=pool_maps[16384][1], labels=labels, masks=masks,
                aupro_ev=aupro_ev, bank_bytes=bytes_cs[16384], scale_weights=scale_weights,
                blur_sigma=bs, blur_ksize=bk, image_pool_k=502,
            )
            r_g2, _ = _fuse_eval_row(
                stage="Stage3B", category=cat, variant=f"S3B_Pool3x3CS_16384_1NN_cal95_{g_tag}",
                spec=spec, native_test_maps=pool_cal_maps[16384][1], labels=labels, masks=masks,
                aupro_ev=aupro_ev, bank_bytes=bytes_cs[16384] + bytes_rcal, scale_weights=scale_weights,
                blur_sigma=bs, blur_ksize=bk, image_pool_k=502,
            )
            rows.extend([r_g1, r_g2])

        if save_visuals and vis_maps:
            save_fp_comparison_grid(
                out_dir / f"stage3b_heavy_{cat}.png",
                category=cat,
                image_paths=split["splits"]["test"]["paths"],
                masks=masks,
                labels=labels,
                named_maps=vis_maps,
                baseline_name="RawCS_16k_raw",
            )

        cat_df = pd.DataFrame([r for r in rows if r["category"] == cat])
        best = cat_df.sort_values("pixel_ap_pct", ascending=False).iloc[0]
        print(
            f"[Stage3B] {cat} ({perf_counter()-t0:.1f}s) | best={best['variant']} "
            f"AP={best['pixel_ap_pct']:.2f}% | AUPRO5={best['aupro_05_pct']:.2f}% | "
            f"I-AUC502={best['image_auroc_pct']:.2f}% | Box7={best['i_auroc_box7_pct']:.2f}% | FPR95={best['fpr_at_95tpr_pct']:.1f}%"
        )
        _free_gpu()

    if own_enc:
        del encoder
        _free_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage3b_codex_heavy_upgrades.csv", index=False)
    return df
