"""Lean 4-cell pipeline for `visa_v2_fg_lab`:
  Cell 1: Baseline B+ & memmap feature cache (auto-reuses `/content/visa_cache`!)
  Cell 2: Floored vs Unfloored vs Shift-Only Conditional Calibration + GOOD #81 native patch trace
  Cell 3: Unsupervised DINOv2 Foreground Mask (PC1-Otsu + Border-Route + PCB Occupancy) + soft/hard audit + GT region loss
  Cell 4: Optional 3x3-Pooled Multi-Scale INT8 Coreset kNN (4k/16k) + Position-Aware PCB + True Gaussian k13
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .calibration import BoundedConditionalCalibrator, KMeansRouter
from .detectors import GlobalPCADetector, StratifiedCoresetKNNDetector
from .diagnostics import save_shared_limit_fg_grid, trace_worst_good_native_patches
from .features import (
    PILOT_CATEGORIES,
    VISA_CATEGORIES,
    FeatureSpec,
    extract_scale_tokens_memmap,
    infer_category_grid_hws,
    load_dinov2_encoder,
    load_visa_manifest_split,
)
from .foreground import (
    ForegroundMaskModel,
    apply_foreground_attenuation,
    audit_foreground_and_background_fps,
    upsample_foreground_masks,
)
from .metrics import FastAUPROEvaluator, evaluate_anomaly_maps, upsample_and_fuse_maps


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class CategoryFeatureCache:
    """Disk-backed FP16 memmap cache compatible with `/content/visa_cache` (identical cache key format!)."""

    def __init__(self, cache_root: Path):
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def get_or_extract(
        self,
        split_data: dict,
        spec: FeatureSpec,
        encoder: torch.nn.Module | None,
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
                    if not p.exists():
                        ok = False
                        break
                    tokens[sp_name].append(np.memmap(p, dtype=np.float16, mode="r", shape=tuple(meta["shapes"][sp_name][s_idx])))
                if not ok:
                    break
            if ok:
                return {"tokens": tokens, "grid_hws": [tuple(x) for x in meta["grid_hws"]], "cache_hit": True}

        if encoder is None:
            encoder = load_dinov2_encoder(spec.arch, device, max_block=max(spec.blocks))

        cat_dir.mkdir(parents=True, exist_ok=True)
        shapes: dict[str, list[list[int]]] = {"build": [], "calibration": [], "test": []}
        tokens = {"build": [], "calibration": [], "test": []}
        for sp_name in ("build", "calibration", "test"):
            paths = split_data["splits"][sp_name]["paths"]
            for s_idx, g_hw in enumerate(grid_hws):
                bsz = batch_size_coarse if (g_hw[0] * g_hw[1] <= 1024) else batch_size_fine
                mm_path = cat_dir / f"{sp_name}_s{s_idx}.fp16"
                arr = extract_scale_tokens_memmap(
                    paths, encoder, device, grid_hw=g_hw, blocks=spec.blocks,
                    norm_mode=spec.norm_mode, patch_size=spec.patch_size, batch_size=bsz, memmap_path=mm_path,
                )
                shapes[sp_name].append(list(arr.shape))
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
        return {"tokens": tokens, "grid_hws": grid_hws, "cache_hit": False}


def _eval_row(
    *,
    cell: str,
    category: str,
    variant: str,
    maps: torch.Tensor,
    labels: np.ndarray,
    masks: np.ndarray,
    aupro_ev: FastAUPROEvaluator,
    bank_bytes: int,
    extra: dict | None = None,
) -> dict:
    met = evaluate_anomaly_maps(labels, masks, maps, image_pool_k=502, aupro_evaluator=aupro_ev)
    row = {
        "cell": cell,
        "category": category,
        "variant": variant,
        "bank_kib": bank_bytes / 1024.0,
        **met,
    }
    if extra:
        row.update(extra)
    return row


def run_cell1_prepare_and_baseline(
    *,
    categories: tuple[str, ...],
    visa_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
    spec: FeatureSpec | None = None,
    num_routes: int = 16,
) -> tuple[dict[str, dict], pd.DataFrame]:
    """Cell 1: Load/extract cached features, fit Global PCA + K-Means router, establish B+ baseline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = spec or FeatureSpec("b14", (5, 6, 7, 8), (28, 56), "square", "raw")
    cache = CategoryFeatureCache(cache_root)
    encoder: torch.nn.Module | None = None

    state: dict[str, dict] = {}
    rows: list[dict] = []

    for cat in categories:
        t0 = perf_counter()
        split = load_visa_manifest_split(manifests_dir / f"{cat}.json", visa_root)
        # Lazy-load DINOv2 only on first cache miss
        feat = cache.get_or_extract(split, spec, encoder, device)
        if not feat["cache_hit"] and encoder is None:
            # Already extracted via lazy load inside get_or_extract; load once for remaining categories
            encoder = load_dinov2_encoder(spec.arch, device, max_block=max(spec.blocks))

        aupro_ev = FastAUPROEvaluator(split["masks"]).on_device(device)
        g_dets, routers = [], []
        g_cal_raw, g_tst_raw, r_cal, r_tst = [], [], [], []
        for s in range(2):
            bt, ct, tt = feat["tokens"]["build"][s], feat["tokens"]["calibration"][s], feat["tokens"]["test"][s]
            gd = GlobalPCADetector.fit(bt, device, ev_threshold=0.99)
            rt = KMeansRouter.fit(bt, device, num_clusters=num_routes, seed=0)
            g_dets.append(gd); routers.append(rt)
            g_cal_raw.append(gd.score_4d(ct, device))
            g_tst_raw.append(gd.score_4d(tt, device))
            r_cal.append(rt.route_4d(ct, device))
            r_tst.append(rt.route_4d(tt, device))

        fused_base = upsample_and_fuse_maps(g_tst_raw, (0.4, 0.6), out_size=(224, 224), blur_ksize=3, blur_sigma=4.0)
        b_bytes = sum(d.deployed_bytes() for d in g_dets)
        row = _eval_row(
            cell="Cell1_Base", category=cat, variant="0_Baseline_Bplus_raw",
            maps=fused_base, labels=split["labels"], masks=split["masks"],
            aupro_ev=aupro_ev, bank_bytes=b_bytes,
            extra={"cache_hit": int(feat["cache_hit"]), "elapsed_s": round(perf_counter() - t0, 1)},
        )
        rows.append(row)

        # Find #1 worst good image under raw baseline (e.g., GOOD #81 on pcb2)
        good_idx = np.flatnonzero(split["labels"] == 0)
        g_flat = fused_base[good_idx].detach().cpu().numpy().reshape(len(good_idx), -1)
        worst_good_idx = int(good_idx[int(np.argmax(np.partition(g_flat, -502, axis=1)[:, -502:].mean(axis=1)))])

        state[cat] = {
            "split": split,
            "feat": feat,
            "spec": spec,
            "aupro_ev": aupro_ev,
            "g_dets": g_dets,
            "routers": routers,
            "g_cal_raw": g_cal_raw,
            "g_tst_raw": g_tst_raw,
            "r_cal": r_cal,
            "r_tst": r_tst,
            "fused_base": fused_base,
            "worst_good_idx": worst_good_idx,
            "num_routes": num_routes,
        }
        print(
            f"[Cell1] {cat:10s} ({perf_counter()-t0:.1f}s, cache_hit={feat['cache_hit']}) | "
            f"Base AP={row['pixel_ap_pct']:.2f}% | AUPRO5={row['aupro_05_pct']:.2f}% | "
            f"I-AUC502={row['image_auroc_pct']:.2f}% | FPR95={row['fpr_at_95tpr_pct']:.1f}% | worst_good=#{worst_good_idx}"
        )
        _free_gpu()

    if encoder is not None:
        del encoder
        _free_gpu()
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cell1_baseline.csv", index=False)
    return state, df


def run_cell2_bounded_calibration(
    state: dict[str, dict],
    *,
    out_dir: Path,
    device: torch.device,
    floor_alpha: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cell 2: On the EXACT SAME global residual, compare raw vs unfloored vs floored (alpha=0.5) vs shift-only."""
    rows: list[dict] = []
    floor_rows: list[dict] = []
    trace_rows: list[dict] = []

    for cat, st in state.items():
        split = st["split"]
        labels, masks, aupro_ev = split["labels"], split["masks"], st["aupro_ev"]
        num_routes = st["num_routes"]
        g_bytes = sum(d.deployed_bytes() for d in st["g_dets"])
        r_bytes = sum(r.deployed_bytes() for r in st["routers"])

        # Fit build-only FG model on fine grid now so native trace can label bg/fg routes accurately
        fg_model = ForegroundMaskModel.fit(
            st["feat"]["tokens"]["build"][1], st["routers"][1], device,
            dilate_patches=1, use_occupancy_prior=cat.startswith("pcb"), seed=0,
        )
        fg_native_test = fg_model.predict_native_masks(st["feat"]["tokens"]["test"][1], st["routers"][1], device)
        st["fg_model"] = fg_model
        st["fg_native_test"] = fg_native_test

        cal_objs: dict[str, list[BoundedConditionalCalibrator]] = {}
        fused_cals: dict[str, torch.Tensor] = {}

        for mode, vname in [
            ("upper95_unfloored", "1_Cal_Unfloored_upper95"),
            ("upper95_floored", f"2_Cal_Floored_a{floor_alpha:.1f}"),
            ("upper95_shift", "3_Cal_ShiftOnly_p95"),
        ]:
            c_list = []
            t_maps = []
            cal_b = 0
            for s in range(2):
                cal = BoundedConditionalCalibrator.fit(
                    st["g_cal_raw"][s].cpu().numpy(), st["r_cal"][s].cpu().numpy(),
                    num_routes=num_routes, mode=mode, floor_alpha=floor_alpha,
                )
                c_list.append(cal)
                cal_b += cal.deployed_bytes()
                t_maps.append(cal.transform(st["g_tst_raw"][s], st["r_tst"][s]))
                if mode == "upper95_floored" and s == 1:
                    for fr in cal.stats.summary_rows():
                        floor_rows.append({"category": cat, "scale": 1, "is_bg_route": int(fg_model.bg_routes[fr["route"]]), **fr})
            cal_objs[mode] = c_list
            fused = upsample_and_fuse_maps(t_maps, (0.4, 0.6), out_size=(224, 224), blur_ksize=3, blur_sigma=4.0)
            fused_cals[mode] = fused
            row = _eval_row(
                cell="Cell2_Cal", category=cat, variant=vname, maps=fused,
                labels=labels, masks=masks, aupro_ev=aupro_ev, bank_bytes=g_bytes + r_bytes + cal_b,
            )
            rows.append(row)

        st["cal_objs"] = cal_objs
        st["fused_cals"] = fused_cals

        # Native `56x56` trace on the #1 worst good image (e.g. GOOD #81 on pcb2!)
        w_idx = st["worst_good_idx"]
        tr = trace_worst_good_native_patches(
            sample_idx=w_idx,
            raw_map_fine=st["g_tst_raw"][1][w_idx].cpu().numpy(),
            route_map_fine=st["r_tst"][1][w_idx].cpu().numpy(),
            fg_mask_fine=fg_native_test[w_idx],
            fg_model=fg_model,
            cal_unfloored=cal_objs["upper95_unfloored"][1],
            cal_floored=cal_objs["upper95_floored"][1],
            cal_shift=cal_objs["upper95_shift"][1],
        )
        for item in tr:
            trace_rows.append({"category": cat, **item})

        print(
            f"[Cell2] {cat:10s} | Unfl AP={rows[-3]['pixel_ap_pct']:.2f}% | "
            f"Floored(0.5) AP={rows[-2]['pixel_ap_pct']:.2f}% (FPR95={rows[-2]['fpr_at_95tpr_pct']:.1f}%) | "
            f"ShiftOnly AP={rows[-1]['pixel_ap_pct']:.2f}% (FPR95={rows[-1]['fpr_at_95tpr_pct']:.1f}%)"
        )

    df = pd.DataFrame(rows)
    df_floor = pd.DataFrame(floor_rows)
    df_trace = pd.DataFrame(trace_rows)
    df.to_csv(out_dir / "cell2_calibration.csv", index=False)
    df_floor.to_csv(out_dir / "cell2_floor_diagnostics.csv", index=False)
    df_trace.to_csv(out_dir / "cell2_worst_good_trace.csv", index=False)
    return df, df_floor, df_trace


def run_cell3_foreground_attenuation_and_audit(
    state: dict[str, dict],
    *,
    out_dir: Path,
    device: torch.device,
    cal_key: str = "upper95_floored",
    save_visuals: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell 3: Evaluate gamma in {1.0 (pos-part control), 0.2 (soft primary), 0.0 (hard)} AFTER blur,
    plus all 3 Codex foreground/background FP & GT-region-loss audits + shared-limit visuals!
    """
    rows: list[dict] = []
    audit_rows: list[dict] = []

    for cat, st in state.items():
        split = st["split"]
        labels, masks, aupro_ev = split["labels"], split["masks"], st["aupro_ev"]
        fg_model: ForegroundMaskModel = st["fg_model"]
        fg_up = upsample_foreground_masks(st["fg_native_test"], out_size=(224, 224), device=device)
        st["fg_up"] = fg_up

        base_cal_map = st["fused_cals"][cal_key]
        unmasked_pos = apply_foreground_attenuation(base_cal_map, fg_up, gamma=1.0)
        soft_map = apply_foreground_attenuation(base_cal_map, fg_up, gamma=0.2)
        hard_map = apply_foreground_attenuation(base_cal_map, fg_up, gamma=0.0)

        # Also evaluate FG attenuation on raw B+ (to show FG effect even without calibration!)
        raw_soft = apply_foreground_attenuation(st["fused_base"], fg_up, gamma=0.2)
        raw_hard = apply_foreground_attenuation(st["fused_base"], fg_up, gamma=0.0)

        g_bytes = sum(d.deployed_bytes() for d in st["g_dets"])
        r_bytes = sum(r.deployed_bytes() for r in st["routers"])
        c_bytes = sum(c.deployed_bytes() for c in st["cal_objs"][cal_key])
        fg_bytes = fg_model.deployed_bytes()

        for vname, mp, bbytes in [
            (f"1_{cal_key}_PosNoMask_g1.0", unmasked_pos, g_bytes + r_bytes + c_bytes),
            (f"2_{cal_key}_SoftFG_g0.2", soft_map, g_bytes + r_bytes + c_bytes + fg_bytes),
            (f"3_{cal_key}_HardFG_g0.0", hard_map, g_bytes + r_bytes + c_bytes + fg_bytes),
            ("4_RawBplus_SoftFG_g0.2", raw_soft, g_bytes + r_bytes + fg_bytes),
            ("5_RawBplus_HardFG_g0.0", raw_hard, g_bytes + r_bytes + fg_bytes),
        ]:
            rows.append(_eval_row(
                cell="Cell3_FG", category=cat, variant=vname, maps=mp,
                labels=labels, masks=masks, aupro_ev=aupro_ev, bank_bytes=bbytes,
            ))

        aud_soft = audit_foreground_and_background_fps(
            labels=labels, gt_masks=masks, unmasked_pos_maps=unmasked_pos,
            attenuated_maps=soft_map, fg_masks_up=fg_up, topk_pixels=502,
        )
        audit_rows.append({
            "category": cat,
            "pc1_border_med": round(fg_model.border_median_pc1, 3),
            "pc1_interior_med": round(fg_model.interior_median_pc1, 3),
            "otsu_thr": round(fg_model.otsu_thr, 3),
            "n_bg_routes": int(fg_model.bg_routes.sum()),
            "used_occ_prior": int(fg_model.use_occupancy_prior),
            **aud_soft,
        })

        if save_visuals:
            vis_dict = {
                "Cal_Unfloored": st["fused_cals"]["upper95_unfloored"].detach().cpu().numpy(),
                "Cal_Floored(g=1.0)": unmasked_pos.detach().cpu().numpy(),
                "SoftFG(g=0.2)": soft_map.detach().cpu().numpy(),
                "HardFG(g=0.0)": hard_map.detach().cpu().numpy(),
            }
            save_shared_limit_fg_grid(
                out_dir / f"cell3_fg_{cat}.png",
                category=cat,
                image_paths=split["splits"]["test"]["paths"],
                gt_masks=masks,
                labels=labels,
                fg_masks_up=fg_up.detach().cpu().numpy(),
                named_calibrated_maps=vis_dict,
                raw_baseline_maps=st["fused_base"].detach().cpu().numpy(),
                forced_good_idx=st["worst_good_idx"],
            )

        print(
            f"[Cell3] {cat:10s} | NoMask AP={rows[-5]['pixel_ap_pct']:.2f}% -> SoftFG(0.2) AP={rows[-4]['pixel_ap_pct']:.2f}% "
            f"| HardFG(0.0) AP={rows[-3]['pixel_ap_pct']:.2f}% | FPR95: {rows[-5]['fpr_at_95tpr_pct']:.1f}%->{rows[-4]['fpr_at_95tpr_pct']:.1f}% "
            f"| GT_reg_lost={int(aud_soft['gt_regions_entirely_outside'])}/{int(aud_soft['gt_regions_total'])} "
            f"| BG_driven_decile={int(aud_soft['worst_decile_bg_driven_count'])}/{int(aud_soft['worst_decile_count'])}"
        )

    df = pd.DataFrame(rows)
    df_aud = pd.DataFrame(audit_rows)
    df.to_csv(out_dir / "cell3_foreground_results.csv", index=False)
    df_aud.to_csv(out_dir / "cell3_foreground_audit.csv", index=False)
    return df, df_aud


def run_cell4_pooled_coreset_challenger(
    state: dict[str, dict],
    *,
    out_dir: Path,
    device: torch.device,
    floor_alpha: float = 0.5,
    fg_gamma: float = 0.2,
    save_visuals: bool = True,
) -> pd.DataFrame:
    """Cell 4 (Optional High-Upside Challenger):
    Reuses cached tokens for 3x3-pooled multi-scale INT8 Coreset (nested 4096 & 16384),
    floored calibration + soft FG attenuation (blur BEFORE FG attenuation!),
    Position-Aware S_lambda(z, p) toggle on PCBs, and True Gaussian (k=13, sigma=2.0) toggle.
    """
    rows: list[dict] = []
    for cat, st in state.items():
        t0 = perf_counter()
        split = st["split"]
        labels, masks, aupro_ev = split["labels"], split["masks"], st["aupro_ev"]
        fg_up = st["fg_up"]
        fg_bytes = st["fg_model"].deployed_bytes()
        r_bytes = sum(r.deployed_bytes() for r in st["routers"])
        is_pcb = cat.startswith("pcb")

        # Fit 3x3-pooled Coreset (M=16384, nested 4096 inside) per scale
        cs_list = []
        cal_maps: dict[int, list[torch.Tensor]] = {4096: [], 16384: []}
        raw_maps: dict[int, list[torch.Tensor]] = {4096: [], 16384: []}
        pos_cal_maps: dict[float, list[torch.Tensor]] = {0.25: [], 0.50: []}
        bytes_m = {4096: 0, 16384: 0}
        bytes_pos = 0
        cal_b = 0

        for s in range(2):
            bt, ct, tt = st["feat"]["tokens"]["build"][s], st["feat"]["tokens"]["calibration"][s], st["feat"]["tokens"]["test"][s]
            cs = StratifiedCoresetKNNDetector.fit(
                bt, st["routers"][s], device,
                coreset_size=16384, max_candidates=65536, proj_dim=64,
                pool_ksize=3, spatial_weight_in_select=(0.25 if is_pcb else 0.0), seed=0,
            )
            cs_list.append(cs)
            bytes_m[4096] += cs.deployed_bytes(4096)
            bytes_m[16384] += cs.deployed_bytes(16384)
            bytes_pos += cs.deployed_bytes(16384, include_coords=True)

            rc_np = st["r_cal"][s].cpu().numpy()
            for m_lim in (4096, 16384):
                kc = cs.score_4d(ct, device, k_neighbors=(1,), m_limit=m_lim)[1]
                kt = cs.score_4d(tt, device, k_neighbors=(1,), m_limit=m_lim)[1]
                raw_maps[m_lim].append(kt)
                cal = BoundedConditionalCalibrator.fit(
                    kc.cpu().numpy(), rc_np, num_routes=st["num_routes"],
                    mode="upper95_floored", floor_alpha=floor_alpha,
                )
                if m_lim == 16384:
                    cal_b += cal.deployed_bytes()
                cal_maps[m_lim].append(cal.transform(kt, st["r_tst"][s]))

            if is_pcb:
                for lam in (0.25, 0.50):
                    kc = cs.score_4d(ct, device, k_neighbors=(1,), m_limit=16384, spatial_lambda=lam)[1]
                    kt = cs.score_4d(tt, device, k_neighbors=(1,), m_limit=16384, spatial_lambda=lam)[1]
                    cal = BoundedConditionalCalibrator.fit(
                        kc.cpu().numpy(), rc_np, num_routes=st["num_routes"],
                        mode="upper95_floored", floor_alpha=floor_alpha,
                    )
                    pos_cal_maps[lam].append(cal.transform(kt, st["r_tst"][s]))

        vis_dict: dict[str, np.ndarray] = {
            "PCA_Floored_SoftFG": apply_foreground_attenuation(st["fused_cals"]["upper95_floored"], fg_up, gamma=fg_gamma).detach().cpu().numpy()
        }

        def _score_and_record(vname: str, native_list: list[torch.Tensor], bbytes: int, bk: int, bs: float, gamma: float, vis_key: str | None = None):
            # ALWAYS blur BEFORE foreground attenuation so blur cannot bleed suppressed background back in!
            fused = upsample_and_fuse_maps(native_list, (0.4, 0.6), out_size=(224, 224), blur_ksize=bk, blur_sigma=bs)
            att = apply_foreground_attenuation(fused, fg_up, gamma=gamma)
            rows.append(_eval_row(
                cell="Cell4_Coreset", category=cat, variant=vname, maps=att,
                labels=labels, masks=masks, aupro_ev=aupro_ev, bank_bytes=bbytes,
                extra={"wall_s": round(perf_counter() - t0, 1)},
            ))
            if vis_key is not None:
                vis_dict[vis_key] = att.detach().cpu().numpy()
            return att

        # Nested 4096 & 16384 (raw-distance softFG vs floored-cal no-mask vs softFG vs hardFG vs Gauss k13 s2)
        for m_lim in (4096, 16384):
            _score_and_record(f"1_Pool3x3_CS{m_lim}_Raw_SoftFG", raw_maps[m_lim], bytes_m[m_lim] + r_bytes + fg_bytes, 3, 4.0, fg_gamma)
            _score_and_record(f"2_Pool3x3_CS{m_lim}_FlCal_NoMask", cal_maps[m_lim], bytes_m[m_lim] + r_bytes + cal_b, 3, 4.0, 1.0)
            _score_and_record(
                f"3_Pool3x3_CS{m_lim}_FlCal_SoftFG", cal_maps[m_lim], bytes_m[m_lim] + r_bytes + cal_b + fg_bytes, 3, 4.0, fg_gamma,
                vis_key=(f"CS{m_lim}_SoftFG" if m_lim == 16384 else None),
            )
            _score_and_record(f"4_Pool3x3_CS{m_lim}_FlCal_HardFG", cal_maps[m_lim], bytes_m[m_lim] + r_bytes + cal_b + fg_bytes, 3, 4.0, 0.0)

        # True Gaussian (k=13, sigma=2.0) on pre-blur 16k floored-cal map
        _score_and_record(
            "5_Pool3x3_CS16384_FlCal_GaussK13S2_SoftFG",
            cal_maps[16384], bytes_m[16384] + r_bytes + cal_b + fg_bytes, 13, 2.0, fg_gamma,
            vis_key="CS16k_G13_SoftFG",
        )

        # Hybrid: 0.5 * PCA_floored + 0.5 * CS16384_floored (pre-FG), then SoftFG
        pca_cal_fused = st["fused_cals"]["upper95_floored"]
        cs16_fused = upsample_and_fuse_maps(cal_maps[16384], (0.4, 0.6), out_size=(224, 224), blur_ksize=3, blur_sigma=4.0)
        hyb_soft = apply_foreground_attenuation(0.5 * pca_cal_fused + 0.5 * cs16_fused, fg_up, gamma=fg_gamma)
        g_bytes = sum(d.deployed_bytes() for d in st["g_dets"])
        rows.append(_eval_row(
            cell="Cell4_Coreset", category=cat, variant="6_Hybrid_PCA_CS16384_FlCal_SoftFG", maps=hyb_soft,
            labels=labels, masks=masks, aupro_ev=aupro_ev,
            bank_bytes=g_bytes + bytes_m[16384] + r_bytes + 2 * cal_b + fg_bytes,
            extra={"wall_s": round(perf_counter() - t0, 1)},
        ))
        vis_dict["Hybrid_SoftFG"] = hyb_soft.detach().cpu().numpy()

        # Position-Aware PCB toggle on SAME 16k bank
        if is_pcb:
            for lam in (0.25, 0.50):
                _score_and_record(
                    f"7_PCB_PosAware_lam{lam:.2f}_CS16384_SoftFG",
                    pos_cal_maps[lam], bytes_pos + r_bytes + cal_b + fg_bytes, 3, 4.0, fg_gamma,
                    vis_key=(f"Pos_{lam:.2f}_SoftFG" if lam == 0.25 else None),
                )

        if save_visuals:
            save_shared_limit_fg_grid(
                out_dir / f"cell4_coreset_{cat}.png",
                category=cat,
                image_paths=split["splits"]["test"]["paths"],
                gt_masks=masks,
                labels=labels,
                fg_masks_up=fg_up.detach().cpu().numpy(),
                named_calibrated_maps=vis_dict,
                raw_baseline_maps=st["fused_base"].detach().cpu().numpy(),
                forced_good_idx=st["worst_good_idx"],
            )

        cat_df = pd.DataFrame([r for r in rows if r["category"] == cat])
        best = cat_df.sort_values("pixel_ap_pct", ascending=False).iloc[0]
        print(
            f"[Cell4] {cat:10s} ({perf_counter()-t0:.1f}s) | best={best['variant']} "
            f"AP={best['pixel_ap_pct']:.2f}% | AUPRO5={best['aupro_05_pct']:.2f}% | "
            f"I-AUC502={best['image_auroc_pct']:.2f}% | Box7={best['i_auroc_box7_pct']:.2f}% | FPR95={best['fpr_at_95tpr_pct']:.1f}%"
        )
        _free_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cell4_coreset_challenger.csv", index=False)
    return df
