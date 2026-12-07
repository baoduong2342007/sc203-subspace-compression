"""V6 Runner: Dual-Backbone (DINOv2-B/14 @ 392+784 + DINOv3-B/16 @ 768) + S2 GPTQ INT4 + L2-Norm.

Uses strictly local pre-exported safetensors encoders (0 downloads) and normal-only fitting.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
from PIL import Image
import timm
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from sc203_bplus.datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from sc203_bplus.features import build_transform
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    bytes_per_column,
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

ROOT = Path(__file__).resolve().parent
MVTEC_RAW = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\cg-mix-experiment\data\mvtec_ad")
VISA_RAW = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\sota-competitors-benchmark\data\visa")
ENC_V2_PATH = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\patchcore-hybrid-agreement\models\encoders-subspace\dinov2-base-reg4-block10-fp16.safetensors")
ENC_V3_PATH = Path(r"D:\APCS\year 2\sc203 Scientific Method\test\patchcore-hybrid-agreement\models\encoders-subspace\dinov3-base-block12-fp16.safetensors")

HARD8 = [
    ("mvtec_ad", "transistor"),
    ("mvtec_ad", "tile"),
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "screw"),
    ("visa", "pcb4"),
    ("visa", "pcb3"),
    ("visa", "pcb2"),
    ("visa", "chewinggum"),
]

DEV27 = [("mvtec_ad", c) for c in DATASET_SOURCES["mvtec_ad"]["categories"]] + [
    ("visa", c) for c in DATASET_SOURCES["visa"]["categories"]
]


def load_offline_dinov3_b16(safetensors_path: Path, device: torch.device) -> torch.nn.Module:
    model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, dynamic_img_size=True)
    model.blocks = model.blocks[:12]
    model.load_state_dict(load_file(str(safetensors_path)), assign=True)
    return model.eval().requires_grad_(False).half().to(device)


@torch.no_grad()
def extract_dual_features(
    paths: list[Path],
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 4,
) -> dict[str, torch.Tensor]:
    """Extract (v2_392, v2_784, v3_768) in FP16 on CPU using local DINOv2 + DINOv3 encoders."""
    tf392 = build_transform(392, preprocessing)
    tf784 = build_transform(784, preprocessing)
    tf768 = build_transform(768, preprocessing)

    def _load3(p: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return tf392(rgb), tf784(rgb), tf768(rgb)

    out_v2_392, out_v2_784, out_v3_768 = [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            triples = list(pool.map(_load3, chunk))
            b392 = torch.stack([x[0] for x in triples], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            b784 = torch.stack([x[1] for x in triples], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            b768 = torch.stack([x[2] for x in triples], dim=0).to(device=device, dtype=torch.float16, non_blocking=True)

            lv2_0 = enc_v2.forward_intermediates(
                b392, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_392.append((sum(t.float() for t in lv2_0) / 5.0).half().cpu())

            lv2_1 = enc_v2.forward_intermediates(
                b784, indices=[5, 6, 7, 8, 9], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v2_784.append((sum(t.float() for t in lv2_1) / 5.0).half().cpu())

            lv3 = enc_v3.forward_intermediates(
                b768, indices=[5, 8, 11], norm=False, stop_early=True, output_fmt="NLC", intermediates_only=True
            )
            out_v3_768.append((sum(t.float() for t in lv3) / 3.0).half().cpu())

    return {
        "v2_392": torch.cat(out_v2_392, dim=0),
        "v2_784": torch.cat(out_v2_784, dim=0),
        "v3_768": torch.cat(out_v3_768, dim=0),
    }


def l2_normalize_tokens(tokens: torch.Tensor) -> torch.Tensor:
    out = []
    for start in range(0, tokens.shape[0], 32):
        x = tokens[start : start + 32].float()
        out.append(F.normalize(x, dim=-1).half().cpu())
    return torch.cat(out, dim=0)


def encode_v6_bank(
    spectra: list[PCASpectrum],
    *,
    codec: str = "int4_dct",
    use_gptq: bool = True,
    scale_weights: tuple[float, ...],
    alloc_weights: tuple[float, ...],
    use_norm_balance: bool = True,
    budget_bytes: int | None = None,
    device: torch.device | None = None,
) -> dict:
    """Encode 1-, 2-, or 3-scale minor bank under SC3B format with optional analytical 1/mean_var scaling."""
    dev = device if device is not None else torch.device("cpu")
    n_scales = len(spectra)

    # 0-byte analytical scale normalization directly from PCA minor eigenvalues: E[||z Q||^2] = sum(lam_minor)
    extras: dict[str, np.ndarray] = {}
    if use_norm_balance:
        inv_vars = []
        for sp in spectra:
            minor_sum = float(sp.evals[sp.k_top :].sum().clamp_min(1e-6).item())
            inv_vars.append(1.0 / minor_sum)
        mean_inv = float(np.mean(inv_vars))
        norm_mult = np.array([v / mean_inv for v in inv_vars], dtype=np.float32)
        extras["scale_mult"] = norm_mult

    cfg = SubspaceCodecConfig(
        side_mode="minor", codec=codec, use_qr=True, budget_bytes=budget_bytes, scale_weights=scale_weights
    )
    caps, alloc_ok = allocate_columns_weighted(spectra, cfg, alloc_weights, extra_arrays=extras if extras else None)

    scale_h = [build_left_dct_hessian(sp, gamma=0.01, device=dev) for sp in spectra] if (codec == "int4_dct" and use_gptq) else None

    def _pack(cur_caps: list[int]) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas, ordered, true_bases = [], [], []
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

        extra_meta = {}
        for name in sorted(extras.keys()):
            arr = np.ascontiguousarray(extras[name])
            extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            ordered.append(arr)

        header = {
            "v": 2,
            "side_mode": "minor",
            "codec": codec,
            "use_qr": True,
            "minor_strategy": "contiguous",
            "alloc": "weighted",
            "sw": list(scale_weights),
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        return serialize_class_bank(header, ordered), header, true_bases

    raw_bytes, header, true_bases = _pack(caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx_max = int(np.argmax(cur_caps))
            cur_caps[idx_max] -= 1
            raw_bytes, header, true_bases = _pack(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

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


def score_v6_bank(
    tokens_per_scale: list[torch.Tensor],
    loaded_bank: dict,
    device: torch.device,
    *,
    out_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = loaded_bank["heads"]
    sw = loaded_bank["header"]["sw"]
    mults = loaded_bank["extra_arrays"].get("scale_mult")
    fused = None
    for idx, (tok, head, w) in enumerate(zip(tokens_per_scale, heads, sw, strict=True)):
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
        fused = (w * up) if fused is None else (fused + w * up)

    return mtop1p_score(fused, frac=0.01), fused


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def run_category_v6(
    dataset: str,
    category: str,
    enc_v2: torch.nn.Module,
    enc_v3: torch.nn.Module,
    device: torch.device,
    out_dir: Path,
    *,
    batch_size: int = 4,
) -> list[dict]:
    cat_key = f"{dataset}__{category}"
    ckpt_json = out_dir / "checkpoints" / f"{cat_key}.json"
    maps_npz = out_dir / "maps_cache" / f"{cat_key}.npz"
    if ckpt_json.exists() and maps_npz.exists():
        return json.loads(ckpt_json.read_text(encoding="utf-8"))

    raw_root = MVTEC_RAW if dataset == "mvtec_ad" else VISA_RAW
    manifest_path = ROOT / "manifests" / dataset / f"{category}.json"
    pp = DATASET_SOURCES[dataset]["preprocessing"]
    split = load_locked_manifest_split(manifest_path, raw_root, mask_size=(224, 224), preprocessing=pp)
    build_paths = split["splits"]["build"]["paths"]
    test_paths = split["splits"]["test"]["paths"]
    labels = split["labels"]
    masks_224 = split["masks"]
    valid_loc = split["valid_loc"]

    t0 = perf_counter()
    bf = extract_dual_features(build_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    tf = extract_dual_features(test_paths, enc_v2, enc_v3, device, pp, batch_size=batch_size)
    ext_sec = perf_counter() - t0

    # Raw spectra
    sp_v2_392 = fit_pca_spectrum(bf["v2_392"], device=device)
    sp_v2_784 = fit_pca_spectrum(bf["v2_784"], device=device)
    sp_v3_768 = fit_pca_spectrum(bf["v3_768"], device=device)

    # L2-normalized tokens + spectra
    bf_l2 = {k: l2_normalize_tokens(v) for k, v in bf.items()}
    tf_l2 = {k: l2_normalize_tokens(v) for k, v in tf.items()}
    sp_l2_v2_392 = fit_pca_spectrum(bf_l2["v2_392"], device=device)
    sp_l2_v2_784 = fit_pca_spectrum(bf_l2["v2_784"], device=device)
    sp_l2_v3_768 = fit_pca_spectrum(bf_l2["v3_768"], device=device)

    valid_masks = masks_224[valid_loc] if not valid_loc.all() else masks_224
    evaluator = ExtendedLocalization(valid_masks, min_small_area=0).on_device(device)

    rows: list[dict] = []
    cached_maps: dict[str, np.ndarray] = {}

    arms = [
        ("V4_b59_int8_256k", [sp_v2_392, sp_v2_784], [tf["v2_392"], tf["v2_784"]], "int8", False, (0.4, 0.6), (0.4, 0.6), False, 256),
        ("V6_l2norm_s2_full", [sp_l2_v2_392, sp_l2_v2_784], [tf_l2["v2_392"], tf_l2["v2_784"]], "int4_dct", True, (0.4, 0.6), (0.4, 0.6), False, None),
        ("V6_l2norm_s2_64k", [sp_l2_v2_392, sp_l2_v2_784], [tf_l2["v2_392"], tf_l2["v2_784"]], "int4_dct", True, (0.4, 0.6), (0.4, 0.6), False, 64),
        ("V6_dual_l2_w15_256k", [sp_l2_v2_392, sp_l2_v2_784, sp_l2_v3_768], [tf_l2["v2_392"], tf_l2["v2_784"], tf_l2["v3_768"]], "int4_dct", True, (0.34, 0.51, 0.15), (0.34, 0.51, 0.15), True, 256),
        ("V6_dual_l2_w25_256k", [sp_l2_v2_392, sp_l2_v2_784, sp_l2_v3_768], [tf_l2["v2_392"], tf_l2["v2_784"], tf_l2["v3_768"]], "int4_dct", True, (0.30, 0.45, 0.25), (0.30, 0.45, 0.25), True, 256),
        ("V6_dual_l2_w45_256k", [sp_l2_v2_392, sp_l2_v2_784, sp_l2_v3_768], [tf_l2["v2_392"], tf_l2["v2_784"], tf_l2["v3_768"]], "int4_dct", True, (0.20, 0.35, 0.45), (0.20, 0.35, 0.45), True, 256),
    ]

    for tag, specs, t_toks, codec, use_gptq, sw, aw, norm_bal, b_kib in arms:
        b_bytes = (b_kib * 1024) if b_kib is not None else None
        t_e = perf_counter()
        enc = encode_v6_bank(
            specs, codec=codec, use_gptq=use_gptq, scale_weights=sw, alloc_weights=aw,
            use_norm_balance=norm_bal, budget_bytes=b_bytes, device=device,
        )
        enc_ms = (perf_counter() - t_e) * 1000.0
        ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
        sc, mp = score_v6_bank(t_toks, ld, device, batch_size=32)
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

    maps_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(maps_npz, masks=masks_224, labels=labels, valid_loc=valid_loc, **{f"map__{k}": v for k, v in cached_maps.items()})
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    del bf, tf, bf_l2, tf_l2, evaluator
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
        def _mean(xs, k):
            vals = [float(x[k]) for x in xs if x[k] is not None]
            return float(np.mean(vals)) if vals else None
        def _eq(k):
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


def run_bootstrap(out_dir: Path, cats: list[tuple[str, str]]) -> dict:
    mv_data, vi_data = {}, {}
    ref_dir = ROOT / "outputs_dev27" / "maps_cache"
    for ds, cat in cats:
        with np.load(out_dir / "maps_cache" / f"{ds}__{cat}.npz") as z:
            d = {k: z[k] for k in z.files}
        if (ref_dir / f"{ds}__{cat}.npz").exists():
            with np.load(ref_dir / f"{ds}__{cat}.npz") as rz:
                if "map__top_fp16_full" in rz.files:
                    d["map__top_fp16_full"] = rz["map__top_fp16_full"]
                if "map__B0_int8_256k" in rz.files:
                    d["map__B0_int8_256k"] = rz["map__B0_int8_256k"]
        if ds == "mvtec_ad":
            mv_data[cat] = d
        else:
            vi_data[cat] = d

    contrasts = [
        ("V6_l2norm_s2_full_vs_V4_256k", "V6_l2norm_s2_full", "V4_b59_int8_256k"),
        ("V6_l2norm_s2_full_vs_B0_256k", "V6_l2norm_s2_full", "B0_int8_256k"),
        ("V6_l2norm_s2_full_vs_top_fp16_full", "V6_l2norm_s2_full", "top_fp16_full"),
        ("V6_l2norm_s2_64k_vs_V4_256k", "V6_l2norm_s2_64k", "V4_b59_int8_256k"),
        ("V6_l2norm_s2_64k_vs_top_fp16_full", "V6_l2norm_s2_64k", "top_fp16_full"),
        ("V6_dual_l2_w15_256k_vs_V4_256k", "V6_dual_l2_w15_256k", "V4_b59_int8_256k"),
        ("V6_dual_l2_w15_256k_vs_top_fp16_full", "V6_dual_l2_w15_256k", "top_fp16_full"),
        ("V6_dual_l2_w25_256k_vs_V4_256k", "V6_dual_l2_w25_256k", "V4_b59_int8_256k"),
        ("V6_dual_l2_w25_256k_vs_top_fp16_full", "V6_dual_l2_w25_256k", "top_fp16_full"),
        ("V6_dual_l2_w45_256k_vs_V4_256k", "V6_dual_l2_w45_256k", "V4_b59_int8_256k"),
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
        rm = _ds(mv_data, 6001)
        rv = _ds(vi_data, 6002)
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
    parser.add_argument("--scope", choices=("hard8", "dev27"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    out_dir = ROOT / f"outputs_v6_{args.scope}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc_v2 = load_offline_dinov2_b14(ENC_V2_PATH, device)
    enc_v3 = load_offline_dinov3_b16(ENC_V3_PATH, device)

    cats = HARD8 if args.scope == "hard8" else DEV27
    all_rows = []
    for ds, cat in cats:
        all_rows.extend(run_category_v6(ds, cat, enc_v2, enc_v3, device, out_dir, batch_size=args.batch_size))

    write_csv(out_dir / "per_category.csv", all_rows)
    write_csv(out_dir / "macro_summary.csv", summarize(all_rows))

    if args.scope == "dev27":
        verdicts = run_bootstrap(out_dir, cats)
        (out_dir / "bootstrap_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
