"""V7 Breakthrough Runner: Regularized Minor Whitening + DINOv3-B/16 Mid-Layers @ 896 + Calibration Normal Z-Fusion.

Strictly normal-only fitting (`build` for PCA/GPTQ/whitening; held-out `calibration` for normal z-stats).
Uses only local pre-exported safetensors encoders (0 downloads).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import json
import math
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from sc203_bplus.features import build_transform
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    quantize_int8_columns,
    quantize_pack_int4_columns,
    select_basis,
    serialize_class_bank,
)

from exp_codecs_and_v4 import (
    allocate_columns_weighted,
    build_left_dct_hessian,
    load_offline_dinov2_b14,
    quantize_int4_gptq,
)
from run_v6_dual import (
    DEV27,
    ENC_V2_PATH,
    ENC_V3_PATH,
    MVTEC_RAW,
    VISA_RAW,
    l2_normalize_tokens,
    load_offline_dinov3_b16,
    write_csv,
)

from exp_paths import locked_manifest

ROOT = Path(__file__).resolve().parent

PILOT10 = [("mvtec_ad", c) for c in ["transistor", "tile", "cable", "screw", "wood"]] + [
    ("visa", c) for c in ["pcb4", "pcb3", "pcb2", "chewinggum", "cashew"]
]


@torch.no_grad()
def extract_v7_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
    include_v3_768: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract raw DINOv2 (392, 784) + L2-normalized DINOv3 (768 b5/8/11 optional, 896 b5..9) FP16 CPU tensors."""
    tf392 = build_transform(392, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf768 = build_transform(768, preprocessing) if include_v3_768 else None
    tf896 = build_transform(896, preprocessing)

    def _load(p: Path) -> tuple[torch.Tensor, ...]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if tf768 is not None:
                return tf392(rgb), tf784(rgb), tf768(rgb), tf896(rgb)
            return tf392(rgb), tf784(rgb), tf896(rgb)

    out_v2_392, out_v2_784, out_v3_768_l2, out_v3_896_l2 = [], [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            items = list(pool.map(_load, chunk))

            b392 = torch.stack([x[0] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_0 = enc_v2.forward_intermediates(
                b392, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_392.append((sum(t.float() for t in lv2_0) / 5.0).half().cpu())
            del b392, lv2_0

            b784 = torch.stack([x[1] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lv2_1 = enc_v2.forward_intermediates(
                b784, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_784.append((sum(t.float() for t in lv2_1) / 5.0).half().cpu())
            del b784, lv2_1

            if tf768 is not None:
                b768 = torch.stack([x[2] for x in items], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
                lv3_768 = enc_v3.forward_intermediates(
                    b768, indices=[5, 8, 11], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                f768 = sum(t.float() for t in lv3_768) / 3.0
                out_v3_768_l2.append(F.normalize(f768, dim=-1).half().cpu())
                del b768, lv3_768, f768
                b896_full = torch.stack([x[3] for x in items], dim=0)
            else:
                b896_full = torch.stack([x[2] for x in items], dim=0)

            # Sub-chunk 896 pass on OOM safety if batch_size > 2
            sub_bs = min(2, len(items)) if b896_full.shape[0] > 2 else b896_full.shape[0]
            sub_chunks = []
            try:
                b896 = b896_full.to(device=device, dtype=torch.float16, non_blocking=True)
                lv3_896 = enc_v3.forward_intermediates(
                    b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                )
                f896 = sum(t.float() for t in lv3_896) / 5.0
                sub_chunks.append(F.normalize(f896, dim=-1).half().cpu())
                del b896, lv3_896, f896
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for s0 in range(0, b896_full.shape[0], sub_bs):
                    b896 = b896_full[s0 : s0 + sub_bs].to(device=device, dtype=torch.float16, non_blocking=True)
                    lv3_896 = enc_v3.forward_intermediates(
                        b896, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
                    )
                    f896 = sum(t.float() for t in lv3_896) / 5.0
                    sub_chunks.append(F.normalize(f896, dim=-1).half().cpu())
                    del b896, lv3_896, f896
            out_v3_896_l2.append(torch.cat(sub_chunks, dim=0) if len(sub_chunks) > 1 else sub_chunks[0])

    res = {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_896_b59_l2": torch.cat(out_v3_896_l2, dim=0),
    }
    if include_v3_768:
        res["v3_768_b5811_l2"] = torch.cat(out_v3_768_l2, dim=0)
    return res


def _compute_scale_mult(
    spectra: list[PCASpectrum], caps: list[int], norm_balance_mode: str
) -> np.ndarray | None:
    if norm_balance_mode == "none":
        return None
    inv_vars: list[float] = []
    for sp, cap in zip(spectra, caps, strict=True):
        if norm_balance_mode == "full_minor":
            minor_sum = float(sp.evals[sp.k_top :].sum().clamp_min(1e-6).item())
        elif norm_balance_mode == "matched_minor":
            m = min(sp.k_minor, max(0, int(cap)))
            if m > 0:
                minor_sum = float(sp.evals[sp.dim - m : sp.dim].sum().clamp_min(1e-6).item())
            else:
                minor_sum = 1.0
        else:
            raise ValueError(f"Unknown norm_balance_mode: {norm_balance_mode}")
        inv_vars.append(1.0 / minor_sum)
    mean_inv = float(np.mean(inv_vars))
    return np.array([v / mean_inv for v in inv_vars], dtype=np.float32)


def _compute_whiten_weights(sp: PCASpectrum, m: int, beta: float, alpha: float) -> np.ndarray:
    if m <= 0 or beta <= 0.0:
        return np.ones((m,), dtype=np.float16)
    lam = sp.evals[sp.dim - m : sp.dim].float().clamp_min(1e-12)
    reg = alpha * lam.mean().clamp_min(1e-12)
    w = (lam + reg).pow(-beta)
    rms = w.square().mean().sqrt().clamp_min(1e-12)
    w = w / rms
    return np.ascontiguousarray(w.cpu().numpy().astype(np.float16))


def _load_v7_heads(
    payload: bytes, device: torch.device, *, true_bases: list[torch.Tensor] | None = None, compute_diagnostics: bool = True
) -> dict:
    ld = load_class_bank(payload, device, true_bases=true_bases, compute_diagnostics=compute_diagnostics)
    extra = ld["extra_arrays"]
    for idx, head in enumerate(ld["heads"]):
        cw_key = f"col_w_{idx}"
        if cw_key in extra and head["m"] > 0:
            cw = torch.as_tensor(extra[cw_key], device=device, dtype=torch.float32)
            head["Q"] = F.normalize(head["Q"], dim=0) * cw.unsqueeze(0)
    return ld


def _per_scale_maps(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> list[torch.Tensor]:
    heads = loaded_bank["heads"]
    mults = loaded_bank["extra_arrays"].get("scale_mult")
    maps: list[torch.Tensor] = []
    for idx, (tok, head) in enumerate(zip(tokens_per_scale, heads, strict=True)):
        n_imgs, n_p, dim = tok.shape
        s_p = int(round(math.sqrt(n_p)))
        mu, q_mat, m = head["mu"], head["Q"], head["m"]
        chunks = []
        for start in range(0, n_imgs, batch_size):
            x = tok[start : start + batch_size].to(device=device, dtype=torch.float32).reshape(-1, dim)
            z = x - mu
            err = torch.zeros(z.shape[0], device=device, dtype=torch.float32) if m == 0 else (z @ q_mat).square().sum(dim=-1)
            chunks.append(err.reshape(-1, s_p, s_p))
        raw_map = torch.cat(chunks, dim=0)
        if mults is not None:
            raw_map = raw_map * float(mults[idx])
        up = F.interpolate(raw_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        up = gaussian_blur_separable(up, k_size=3, sigma=4.0)
        maps.append(up)
    return maps


def score_v7_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    fusion_mode: str = "linear",
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    maps = _per_scale_maps(tokens_per_scale, loaded_bank, device, out_size=out_size, batch_size=batch_size)
    sw = loaded_bank["header"]["sw"]
    extra = loaded_bank["extra_arrays"]

    if fusion_mode == "linear":
        fused = sum(float(w) * mp for w, mp in zip(sw, maps, strict=True))
    elif fusion_mode in ("zcal", "zmax"):
        cal_mu = extra["cal_mu"]
        cal_std = extra["cal_std"]
        z_maps = [(mp - float(cal_mu[i])) / max(float(cal_std[i]), 1e-6) for i, mp in enumerate(maps)]
        fused = sum(float(w) * zm for w, zm in zip(sw, z_maps, strict=True))
        if fusion_mode == "zmax" and len(z_maps) >= 3:
            fused = fused + 0.20 * torch.maximum(z_maps[1], z_maps[2])
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    return mtop1p_score(fused, frac=0.01), fused


def encode_v7_bank(
    spectra: list[PCASpectrum],
    *,
    codec: str = "int4_dct",
    use_gptq: bool = True,
    scale_weights: tuple[float, ...],
    alloc_weights: tuple[float, ...],
    norm_balance_mode: str = "matched_minor",
    whiten_beta: float = 0.0,
    whiten_alpha: float = 0.5,
    fusion_mode: str = "linear",
    cal_tokens_per_scale: list[torch.Tensor] | None = None,
    budget_bytes: int | None = None,
    device: torch.device | None = None,
) -> dict:
    """Encode 1-, 2-, or 3-scale bank under SC3B format with optional whitening, m-matched scaling, and cal z-stats."""
    dev = device if device is not None else torch.device("cpu")
    n_scales = len(spectra)
    use_qr = whiten_beta <= 0.0
    use_cal_z = fusion_mode in ("zcal", "zmax")

    # Build fixed-shape template extra_arrays so allocate_columns_weighted reserves exact metadata + payload bytes
    template_extras: dict[str, np.ndarray] = {}
    if norm_balance_mode != "none":
        template_extras["scale_mult"] = np.ones((n_scales,), dtype=np.float32)
    if whiten_beta > 0.0:
        for idx, sp in enumerate(spectra):
            template_extras[f"col_w_{idx}"] = np.ones((sp.k_minor,), dtype=np.float16)
    if use_cal_z:
        template_extras["cal_mu"] = np.zeros((n_scales,), dtype=np.float32)
        template_extras["cal_std"] = np.ones((n_scales,), dtype=np.float32)

    cfg = SubspaceCodecConfig(
        side_mode="minor", codec=codec, use_qr=use_qr, budget_bytes=budget_bytes, scale_weights=scale_weights
    )
    caps, alloc_ok = allocate_columns_weighted(
        spectra, cfg, alloc_weights, extra_arrays=template_extras if template_extras else None
    )

    scale_h = (
        [build_left_dct_hessian(sp, gamma=0.01, device=dev) for sp in spectra]
        if (codec == "int4_dct" and use_gptq)
        else None
    )

    def _pack(
        cur_caps: list[int],
        cal_mu_val: np.ndarray | None = None,
        cal_std_val: np.ndarray | None = None,
    ) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
        extras: dict[str, np.ndarray] = {}
        smult = _compute_scale_mult(spectra, cur_caps, norm_balance_mode)
        if smult is not None:
            extras["scale_mult"] = smult

        for idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(sp, "minor", max_cols=cap, minor_strategy="contiguous")
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            arrays: dict[str, np.ndarray] = {"mu": mu_fp16}
            if codec == "int8":
                q, sc = quantize_int8_columns(u_true)
                arrays["basis"] = q
                arrays["scales"] = sc
            elif codec == "int4_dct":
                if use_gptq and scale_h is not None:
                    h_mat, c_d = scale_h[idx]
                    v = (c_d.float() @ u_true.to(dev)) if m > 0 else u_true.to(dev)
                    packed, sc = quantize_int4_gptq(v, h_mat, use_h_clip=False)
                else:
                    c_d = dct2_matrix(dim, dtype=torch.float32)
                    v = (c_d @ u_true) if m > 0 else u_true
                    packed, sc = quantize_pack_int4_columns(v)
                arrays["basis"] = packed
                arrays["scales"] = sc
            else:
                raise ValueError(codec)

            if whiten_beta > 0.0:
                extras[f"col_w_{idx}"] = _compute_whiten_weights(sp, m, whiten_beta, whiten_alpha)

            scale_metas.append({
                "dim": dim, "m": m, "full_m": full_m, "k_top": sp.k_top,
                "side": chosen_side, "codec": codec,
                "arrays": {
                    name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                    for name, arr in arrays.items()
                },
            })
            true_bases.append(u_true)
            for name in sorted(arrays.keys()):
                ordered.append(arrays[name])

        if use_cal_z:
            extras["cal_mu"] = (
                np.ascontiguousarray(cal_mu_val.astype(np.float32))
                if cal_mu_val is not None
                else np.zeros((n_scales,), dtype=np.float32)
            )
            extras["cal_std"] = (
                np.ascontiguousarray(cal_std_val.astype(np.float32))
                if cal_std_val is not None
                else np.ones((n_scales,), dtype=np.float32)
            )

        extra_meta = {}
        for name in sorted(extras.keys()):
            arr = np.ascontiguousarray(extras[name])
            extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            ordered.append(arr)

        header = {
            "v": 2,
            "side_mode": "minor",
            "codec": codec,
            "use_qr": use_qr,
            "minor_strategy": "contiguous",
            "alloc": "weighted",
            "sw": list(scale_weights),
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        return serialize_class_bank(header, ordered), header, true_bases

    cur_caps = list(caps)
    raw_bytes, header, true_bases = _pack(cur_caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    if use_cal_z:
        if cal_tokens_per_scale is None:
            raise ValueError("cal_tokens_per_scale required when fusion_mode uses calibration z-stats")
        ld_cal = _load_v7_heads(raw_bytes, dev, compute_diagnostics=False)
        cal_maps = _per_scale_maps(cal_tokens_per_scale, ld_cal, dev, out_size=(224, 224), batch_size=32)
        mu_arr = np.array([float(cm.mean().item()) for cm in cal_maps], dtype=np.float32)
        std_arr = np.array([max(float(cm.std().item()), 1e-6) for cm in cal_maps], dtype=np.float32)
        del ld_cal, cal_maps
        raw_bytes, header, true_bases = _pack(cur_caps, cal_mu_val=mu_arr, cal_std_val=std_arr)

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": len(zlib.compress(raw_bytes, level=6)),
        "feasible": bool(feasible),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
    }


def run_category_v7(
    dataset: str,
    category: str,
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    batch_size: int = 4,
    arms_mode: str = "pilot10",
) -> list[dict]:
    cat_key = f"{dataset}__{category}"
    ckpt_json = out_dir / "checkpoints" / f"{cat_key}.json"
    maps_npz = out_dir / "maps_cache" / f"{cat_key}.npz"
    if ckpt_json.exists() and maps_npz.exists():
        return json.loads(ckpt_json.read_text(encoding="utf-8"))

    raw_root = MVTEC_RAW if dataset == "mvtec_ad" else VISA_RAW
    manifest_path = locked_manifest(dataset, category)
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    cal_paths = split["splits"]["calibration"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    need_cal = arms_mode == "pilot10"
    include_v3_768 = arms_mode == "pilot10"

    t0 = perf_counter()
    bf = extract_v7_features(build_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size, include_v3_768=include_v3_768)
    cf = (
        extract_v7_features(cal_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size, include_v3_768=False)
        if need_cal
        else None
    )
    tf = extract_v7_features(test_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size, include_v3_768=include_v3_768)
    ext_sec = perf_counter() - t0

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    def _eval_arm(
        tag: str,
        specs: list[PCASpectrum],
        t_toks: list[torch.Tensor],
        cal_toks: list[torch.Tensor] | None,
        codec: str,
        use_gptq: bool,
        sw: tuple[float, ...],
        aw: tuple[float, ...],
        norm_bal: str,
        whiten_beta: float,
        whiten_alpha: float,
        fusion_mode: str,
        b_kib: int | None,
    ) -> None:
        b_bytes = (b_kib * 1024) if b_kib is not None else None
        t_e = perf_counter()
        enc = encode_v7_bank(
            specs,
            codec=codec,
            use_gptq=use_gptq,
            scale_weights=sw,
            alloc_weights=aw,
            norm_balance_mode=norm_bal,
            whiten_beta=whiten_beta,
            whiten_alpha=whiten_alpha,
            fusion_mode=fusion_mode,
            cal_tokens_per_scale=cal_toks,
            budget_bytes=b_bytes,
            device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = _load_v7_heads(enc["payload"], device, true_bases=enc["true_bases"], compute_diagnostics=True)
        sc, mp = score_v7_bank(t_toks, ld, device, fusion_mode=fusion_mode, batch_size=32)
        met = evaluate_predictions(labels, masks_224, sc, mp, device, evaluator=evaluator)
        diags = ld["diagnostics"]
        rows.append({
            "dataset": dataset,
            "category": category,
            "tag": tag,
            "budget_kib": b_kib if b_kib else -1,
            "feasible": int(enc["feasible"]),
            "raw_bytes": enc["raw_bytes"],
            "raw_kib": enc["raw_bytes"] / 1024.0,
            "cols": "/".join(str(c) for c in enc["cols_per_scale"]),
            "full_ranks": "/".join(str(c) for c in enc["full_ranks"]),
            "rank_deficient_any": int(any(d["rank_deficient"] for d in diags)),
            "encode_ms": enc_ms,
            "load_ms": ld["load_ms"],
            "aupro_05_pct": 100.0 * met["aupro_05"],
            "aupro_30_pct": 100.0 * met["aupro_30"],
            "small_aupro_05_pct": (100.0 * met["small_aupro_05"]) if met["small_aupro_05"] is not None else None,
            "small_frac_aupro_05_pct": (100.0 * met["small_frac_aupro_05"]) if met["small_frac_aupro_05"] is not None else None,
            "pixel_ap_pct": 100.0 * met["pixel_ap"],
            "pixel_auroc_pct": 100.0 * met["pixel_auroc"],
            "image_auroc_pct": 100.0 * met["image_auroc"],
            "image_ap_pct": 100.0 * met["image_ap"],
        })
        cached_maps[tag] = mp.detach().cpu().numpy().astype(np.float16)

    # 1. Raw V4 baseline first, then overwrite raw v2 tensors with L2-normalized ones to save RAM
    sp_v2_392_raw = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v2_784_raw = fit_pca_spectrum(bf["v2_784"], device=device)
    _eval_arm(
        "V4_b59_int8_256k",
        [sp_v2_392_raw, sp_v2_784_raw],
        [tf["v2_392"], tf["v2_784"]],
        None,
        "int8",
        False,
        (0.4, 0.6),
        (0.4, 0.6),
        "none",
        0.0,
        0.0,
        "linear",
        256,
    )
    del sp_v2_392_raw, sp_v2_784_raw

    # Replace raw v2 in-place with L2-normalized tokens
    for d in (bf, cf, tf):
        if d is not None:
            d["v2_392"] = l2_normalize_tokens(d["v2_392"])
            d["v2_784"] = l2_normalize_tokens(d["v2_784"])
    gc.collect()

    sp_l2_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_l2_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_l2_v3_896 = fit_pca_spectrum(bf["v3_896_b59_l2"], device=device)

    v2_t = [tf["v2_392"], tf["v2_784"]]
    v3_896_t = [tf["v2_392"], tf["v2_784"], tf["v3_896_b59_l2"]]
    v3_896_s = [sp_l2_v2_392, sp_l2_v2_784, sp_l2_v3_896]

    if arms_mode == "pilot10":
        assert cf is not None
        sp_l2_v3_768 = fit_pca_spectrum(bf["v3_768_b5811_l2"], device=device)
        v3_896_c = [cf["v2_392"], cf["v2_784"], cf["v3_896_b59_l2"]]
        # 2. Exact V6.1 reference arm
        _eval_arm(
            "V6_dual_l2_w25_256k",
            [sp_l2_v2_392, sp_l2_v2_784, sp_l2_v3_768],
            [tf["v2_392"], tf["v2_784"], tf["v3_768_b5811_l2"]],
            None, "int4_dct", True, (0.30, 0.45, 0.25), (0.30, 0.45, 0.25), "full_minor", 0.0, 0.0, "linear", 256,
        )
        # 3-4. Single-backbone DINOv2 + Shrinkage Whitening
        _eval_arm("V7_v2_whiten_a05_256k", [sp_l2_v2_392, sp_l2_v2_784], v2_t, None, "int4_dct", True, (0.4, 0.6), (0.4, 0.6), "none", 0.5, 0.5, "linear", 256)
        _eval_arm("V7_v2_whiten_a05_64k", [sp_l2_v2_392, sp_l2_v2_784], v2_t, None, "int4_dct", True, (0.4, 0.6), (0.4, 0.6), "none", 0.5, 0.5, "linear", 64)
        # 5-6. DINOv3 b5..9 @ 896 + exact m-matched scaling
        _eval_arm("V7_dual_v3b59_896_w25_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.30, 0.45, 0.25), (0.30, 0.45, 0.25), "matched_minor", 0.0, 0.0, "linear", 256)
        _eval_arm("V7_dual_v3b59_896_w35_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.25, 0.40, 0.35), (0.25, 0.40, 0.35), "matched_minor", 0.0, 0.0, "linear", 256)
        # 7. + Shrinkage Whitening
        _eval_arm("V7_dual_v3b59_whiten_w25_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.30, 0.45, 0.25), (0.30, 0.45, 0.25), "matched_minor", 0.5, 0.5, "linear", 256)
        # 8-11. + Calibration Normal Z-Fusion & Soft-Max Boost
        _eval_arm("V7_dual_v3b59_zcal_w30_256k", v3_896_s, v3_896_t, v3_896_c, "int4_dct", True, (0.28, 0.42, 0.30), (0.28, 0.42, 0.30), "matched_minor", 0.0, 0.0, "zcal", 256)
        _eval_arm("V7_dual_v3b59_whiten_zcal_w30_256k", v3_896_s, v3_896_t, v3_896_c, "int4_dct", True, (0.28, 0.42, 0.30), (0.28, 0.42, 0.30), "matched_minor", 0.5, 0.5, "zcal", 256)
        _eval_arm("V7_dual_v3b59_whiten_zmax_256k", v3_896_s, v3_896_t, v3_896_c, "int4_dct", True, (0.28, 0.42, 0.30), (0.28, 0.42, 0.30), "matched_minor", 0.5, 0.5, "zmax", 256)
        _eval_arm("V7_dual_v3b59_whiten_zcal_64k", v3_896_s, v3_896_t, v3_896_c, "int4_dct", True, (0.28, 0.42, 0.30), (0.28, 0.42, 0.30), "matched_minor", 0.5, 0.5, "zcal", 64)
    elif arms_mode == "dev27":
        # 2. Standalone DINOv3-B/16 b5..9 @ 896
        _eval_arm("V7_v3b59_896_only_256k", [sp_l2_v3_896], [tf["v3_896_b59_l2"]], None, "int4_dct", True, (1.0,), (1.0,), "none", 0.0, 0.0, "linear", 256)
        # 3-5. Weight sweep w25 / w35 / w45 under 256 KiB
        _eval_arm("V7_dual_v3b59_896_w25_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.30, 0.45, 0.25), (0.30, 0.45, 0.25), "matched_minor", 0.0, 0.0, "linear", 256)
        _eval_arm("V7_dual_v3b59_896_w35_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.25, 0.40, 0.35), (0.25, 0.40, 0.35), "matched_minor", 0.0, 0.0, "linear", 256)
        _eval_arm("V7_dual_v3b59_896_w45_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), "matched_minor", 0.0, 0.0, "linear", 256)
        # 6. Whitening + w35 under 256 KiB
        _eval_arm("V7_dual_v3b59_whiten_w35_256k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.25, 0.40, 0.35), (0.25, 0.40, 0.35), "matched_minor", 0.5, 0.5, "linear", 256)
        # 7-9. Budget scaling 128 KiB and 64 KiB
        _eval_arm("V7_dual_v3b59_896_w35_128k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.25, 0.40, 0.35), (0.25, 0.40, 0.35), "matched_minor", 0.0, 0.0, "linear", 128)
        _eval_arm("V7_dual_v3b59_896_w35_64k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.25, 0.40, 0.35), (0.25, 0.40, 0.35), "matched_minor", 0.0, 0.0, "linear", 64)
        _eval_arm("V7_dual_v3b59_whiten_w35_64k", v3_896_s, v3_896_t, None, "int4_dct", True, (0.25, 0.40, 0.35), (0.25, 0.40, 0.35), "matched_minor", 0.5, 0.5, "linear", 64)
    else:
        raise ValueError(f"Unsupported arms_mode: {arms_mode}")

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del bf, cf, tf, evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{dataset}/{category}] done ({len(rows)} arms, feat={ext_sec:.1f}s)", flush=True)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(r["tag"], []).append(r)
    out = []
    for tag, items in by_tag.items():
        mv = [x for x in items if x["dataset"] == "mvtec_ad"]
        vi = [x for x in items if x["dataset"] == "visa"]

        def _mean(xs: list[dict], k: str) -> float | None:
            vals = [float(x[k]) for x in xs if x[k] is not None]
            return float(np.mean(vals)) if vals else None

        def _eq(k: str) -> float | None:
            m, v = _mean(mv, k), _mean(vi, k)
            return 0.5 * (m + v) if (m is not None and v is not None) else (m if m is not None else v)

        out.append({
            "tag": tag,
            "budget_kib": items[0]["budget_kib"],
            "n_cats": len(items),
            "feasible_ok": sum(x["feasible"] for x in items),
            "rank_def_cnt": sum(x["rank_deficient_any"] for x in items),
            "raw_kib_eq": _eq("raw_kib"),
            "raw_kib_max": max(float(x["raw_kib"]) for x in items),
            "mvtec_aupro05": _mean(mv, "aupro_05_pct"),
            "visa_aupro05": _mean(vi, "aupro_05_pct"),
            "dev_aupro05": _eq("aupro_05_pct"),
            "dev_small_pro05": _eq("small_aupro_05_pct"),
            "dev_pixel_ap": _eq("pixel_ap_pct"),
            "dev_image_auroc": _eq("image_auroc_pct"),
        })
    return out


def run_bootstrap_v7(out_dir: Path, cats: list[tuple[str, str]]) -> dict:
    mv_data, vi_data = {}, {}
    ref_v4_dir = ROOT / "outputs_dev27" / "maps_cache"
    ref_v6_dir = ROOT / "outputs_v6_dev27" / "maps_cache"
    for ds, cat in cats:
        with np.load(out_dir / "maps_cache" / f"{ds}__{cat}.npz") as z:
            d = {k: z[k] for k in z.files}
        if (ref_v4_dir / f"{ds}__{cat}.npz").exists():
            with np.load(ref_v4_dir / f"{ds}__{cat}.npz") as rz:
                for k in ("map__top_fp16_full", "map__B0_int8_256k"):
                    if k in rz.files:
                        d[k] = rz[k]
        if (ref_v6_dir / f"{ds}__{cat}.npz").exists():
            with np.load(ref_v6_dir / f"{ds}__{cat}.npz") as rz6:
                for k in ("map__V6_dual_l2_w25_256k", "map__V6_l2norm_s2_64k"):
                    if k in rz6.files:
                        d[k] = rz6[k]
        if ds == "mvtec_ad":
            mv_data[cat] = d
        else:
            vi_data[cat] = d

    contrasts = [
        ("V7_w35_256k_vs_V4_256k", "V7_dual_v3b59_896_w35_256k", "V4_b59_int8_256k"),
        ("V7_w35_256k_vs_V6_w25_256k", "V7_dual_v3b59_896_w35_256k", "V6_dual_l2_w25_256k"),
        ("V7_w35_256k_vs_B0_256k", "V7_dual_v3b59_896_w35_256k", "B0_int8_256k"),
        ("V7_w35_256k_vs_top_fp16_full", "V7_dual_v3b59_896_w35_256k", "top_fp16_full"),
        ("V7_w45_256k_vs_V4_256k", "V7_dual_v3b59_896_w45_256k", "V4_b59_int8_256k"),
        ("V7_w45_256k_vs_V7_w35_256k", "V7_dual_v3b59_896_w45_256k", "V7_dual_v3b59_896_w35_256k"),
        ("V7_w45_256k_vs_top_fp16_full", "V7_dual_v3b59_896_w45_256k", "top_fp16_full"),
        ("V7_whiten_w35_256k_vs_V4_256k", "V7_dual_v3b59_whiten_w35_256k", "V4_b59_int8_256k"),
        ("V7_whiten_w35_256k_vs_V7_w35_256k", "V7_dual_v3b59_whiten_w35_256k", "V7_dual_v3b59_896_w35_256k"),
        ("V7_whiten_w35_256k_vs_top_fp16_full", "V7_dual_v3b59_whiten_w35_256k", "top_fp16_full"),
        ("V7_w35_128k_vs_V4_256k", "V7_dual_v3b59_896_w35_128k", "V4_b59_int8_256k"),
        ("V7_w35_128k_vs_top_fp16_full", "V7_dual_v3b59_896_w35_128k", "top_fp16_full"),
        ("V7_w35_64k_vs_V4_256k", "V7_dual_v3b59_896_w35_64k", "V4_b59_int8_256k"),
        ("V7_w35_64k_vs_V6_64k", "V7_dual_v3b59_896_w35_64k", "V6_l2norm_s2_64k"),
        ("V7_w35_64k_vs_top_fp16_full", "V7_dual_v3b59_896_w35_64k", "top_fp16_full"),
        ("V7_whiten_w35_64k_vs_V4_256k", "V7_dual_v3b59_whiten_w35_64k", "V4_b59_int8_256k"),
        ("V7_whiten_w35_64k_vs_V6_64k", "V7_dual_v3b59_whiten_w35_64k", "V6_l2norm_s2_64k"),
        ("V7_whiten_w35_64k_vs_top_fp16_full", "V7_dual_v3b59_whiten_w35_64k", "top_fp16_full"),
        ("V7_v3_only_256k_vs_V4_256k", "V7_v3b59_896_only_256k", "V4_b59_int8_256k"),
    ]
    verdicts = {}
    for cname, tag_a, tag_b in contrasts:
        if any(f"map__{tag_b}" not in d for d in mv_data.values()):
            continue

        def _ds(ds_dict, seed):
            items = [{
                "category": cat, "masks": d["masks"], "labels": d["labels"], "valid_loc": d["valid_loc"],
                "maps_a": d[f"map__{tag_a}"], "maps_b": d[f"map__{tag_b}"],
            } for cat, d in sorted(ds_dict.items())]
            return paired_image_bootstrap(items, n_resamples=10_000, fpr_cap=0.05, seed=seed)

        rm = _ds(mv_data, 7001)
        rv = _ds(vi_data, 7002)
        eq = 0.5 * (rm["macro_samples_pp"] + rv["macro_samples_pp"])
        verdicts[cname] = {
            "tag_a": tag_a, "tag_b": tag_b,
            "mvtec_delta_mean_pp": rm["macro_delta_mean_pp"],
            "mvtec_ci95": [rm["macro_ci95_low_pp"], rm["macro_ci95_high_pp"]],
            "visa_delta_mean_pp": rv["macro_delta_mean_pp"],
            "visa_ci95": [rv["macro_ci95_low_pp"], rv["macro_ci95_high_pp"]],
            "eq_macro_delta_mean_pp": float(np.mean(eq)),
            "eq_macro_ci95": [float(np.percentile(eq, 2.5)), float(np.percentile(eq, 97.5))],
        }
        print(f"[BOOT] {cname}: EqMacro={verdicts[cname]['eq_macro_delta_mean_pp']:+.3f} pp {verdicts[cname]['eq_macro_ci95']}", flush=True)
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("pilot10", "dev27"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = ROOT / f"outputs_v7_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)

    cats = PILOT10 if args.scope == "pilot10" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v7(ds, cat, enc_v2, enc_v3, device, out_dir, batch_size=args.batch_size, arms_mode=args.scope))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))

    if args.scope == "dev27":
        verdicts = run_bootstrap_v7(out_dir, cats)
        (out_dir / "bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
