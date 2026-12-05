"""Matched-FP16 pure-forward (3 trials x 100 steps) + separate end-to-end isolated hardware profiler."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import timm
import torch
from torch.nn import functional as F
from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

from common import (
    ENCODERS_DIR,
    HYBRID_DIR,
    ROOT,
    TEST_ROOT,
    load_kolektor_split,
    load_mvtec_split,
    load_visa_split,
    save_json,
    setup_anomalib_paths,
    start_device,
)

setup_anomalib_paths()

for extra in (HYBRID_DIR, HYBRID_DIR / "src" / "advanced", TEST_ROOT / "cg-mix-experiment"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from advanced import DENSE, GRIDS, HEADS, IMAGE, Predictor, compact_wrn_embeddings, encode_dino, encode_tensors, encoders, predict_compact  # noqa: E402
from anomalib.models.image.dinomaly.torch_model import DinomalyModel  # noqa: E402
from anomalib.models.image.inp_former.torch_model import InpFormerModel  # noqa: E402
from anomalib.models.image.rad.torch_model import RadModel  # noqa: E402
from anomalib.models.image.reverse_distillation.anomaly_map import AnomalyMapGenerationMode  # noqa: E402
from anomalib.models.image.reverse_distillation.torch_model import ReverseDistillationModel  # noqa: E402
from anomalib.models.image.supersimplenet.torch_model import FeatureAdapter, SegmentationDetectionModule, SupersimplenetModel  # noqa: E402
from benchmark import coreset, measure  # noqa: E402
from benchmark_ensemble import METHODS as ENSEMBLE_METHODS, assemble  # noqa: E402
from cg_mix import HEAD_SPECS, assemble_zip_archive, build_normal_pool, compute_scale, pack_head_bank, select_coreset  # noqa: E402
from cluster_centroids import fit_centroids  # noqa: E402
from compression import fit_bank  # noqa: E402
from experiment import Scorer  # noqa: E402
from harmonize_hybrids import extract_hybrid_test_features  # noqa: E402
from raw_scores import CosineBank, full_frame_views, views  # noqa: E402
from run_multiseed_hybrids import (  # noqa: E402
    add_spatial_coarse,
    normal_pool_seeded,
    replacement_heads_seeded,
    sample_pools_multiseed_fullframe,
    score_raw_split_feats,
    serialize_hybrid_fullframe,
)
from search_50 import TrialPredictor, extra_components, fuse, package as package_trial, predict_trial, scorer_components  # noqa: E402

OUT_DIR = ROOT / "outputs" / "profile_fp16"
BANK_CACHE_DIR = ROOT / "outputs" / "profile_banks"
CKPT_DIR = ROOT / "checkpoints"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

HYBRID_MODELS = (
    "hybrid-agreement-compact",
    "compact__fine-context",
    "mix-dino",
    "mix-all",
    "hybrid-compact-mid",
    "cg-mix-b+c+d",
)
SOTA_MODELS = (
    "subspacead-s14-reg-ev99",
    "subspacead-s14-reg-k48",
    "subspacead-b14-reg-ev99",
    "anomalydino-b14-reg4",
    "anomalydino-b14-reg4-submb",
    "rad-dinov3-b16",
    "dinomaly-s14-reg4",
    "dinomaly-b14-reg4",
    "inp-former-b14-reg4",
    "supersimplenet-wrn50",
    "rd4ad-wrn50",
    "rd4ad-wrn50-200ep",
)
MULTISCALE_MODELS = (
    "multiscale-subspace-s14",
    "multiscale-subspace-b14",
    "multiscale-subspace-dual",
    "multiscale-subspace-v2-s14",
    "multiscale-subspace-v2-b14",
    "multiscale-subspace-v2-dual",
)
ALL_16_MODELS = HYBRID_MODELS + SOTA_MODELS
ALL_19_MODELS = ALL_16_MODELS + MULTISCALE_MODELS


def make_tf(resize_hw, crop_hw=None, bicubic=True):
    ops = [
        ToImage(),
        Resize(resize_hw, interpolation=InterpolationMode.BICUBIC if bicubic else InterpolationMode.BILINEAR, antialias=True),
    ]
    if crop_hw is not None:
        ops.append(CenterCrop(crop_hw))
    ops.extend([ToDtype(torch.float32, scale=True), Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    return Compose(ops)


def gaussian_blur_cv2_style(maps_t: torch.Tensor, k_size: int = 3, sigma: float = 4.0) -> torch.Tensor:
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps_t.device, dtype=torch.float64)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = (k1 / k1.sum()).float()
    x = maps_t.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x.squeeze(1)


def load_split_any(dataset: str, category: str) -> dict:
    if dataset == "mvtec_ad":
        return load_mvtec_split(category)
    if dataset == "kolektor_sdd2":
        return load_kolektor_split()
    if dataset == "visa":
        return load_visa_split(category)
    raise ValueError(f"Unsupported dataset: {dataset}")


def existing_hybrid_bank_path(dataset: str, category: str, model_name: str) -> Path | None:
    if dataset == "mvtec_ad":
        candidates = {
            "hybrid-agreement-compact": HYBRID_DIR / "models" / "banks-compact" / f"{category}.zip",
            "compact__fine-context": HYBRID_DIR / "outputs" / "search-50" / "final-banks" / "compact__fine-context" / f"{category}.zip",
            "mix-dino": HYBRID_DIR / "outputs" / "ensemble" / "banks" / "mix-dino" / f"{category}.zip",
            "mix-all": HYBRID_DIR / "outputs" / "ensemble" / "banks" / "mix-all" / f"{category}.zip",
            "hybrid-compact-mid": TEST_ROOT / "patchcore-compression" / "PatchCore-Advanced" / "results" / "models" / category / "0" / "hybrid-compact-mid.zip",
            "cg-mix-b+c+d": TEST_ROOT / "cg-mix-experiment" / "outputs" / "banks" / category / "0" / "B+C+D.zip",
        }
        p = candidates.get(model_name)
        if p and p.exists():
            return p
    elif dataset == "kolektor_sdd2":
        candidates = {
            "hybrid-compact-mid": HYBRID_DIR / "outputs" / "kolektor-sdd2" / "transfer" / "banks" / "hybrid-compact-mid.zip",
            "hybrid-agreement-compact": HYBRID_DIR / "outputs" / "kolektor-sdd2" / "transfer" / "banks" / "hybrid-agreement-compact.zip",
            "mix-dino": HYBRID_DIR / "outputs" / "kolektor-sdd2" / "transfer" / "banks" / "mix-dino.zip",
            "mix-all": HYBRID_DIR / "outputs" / "kolektor-sdd2" / "transfer" / "banks" / "mix-all.zip",
        }
        p = candidates.get(model_name)
        if p and p.exists():
            return p
    cached = BANK_CACHE_DIR / dataset / category / f"{model_name}.zip"
    return cached if cached.exists() else None


def ensure_all_bank_caches(dataset: str, category: str) -> None:
    """Cache Hybrid seed-0 .zips and Training-Free SOTA FP16 fitted banks once before isolated worker trials."""
    dest_dir = BANK_CACHE_DIR / dataset / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    split = load_split_any(dataset, category)
    build_paths = split["splits"]["build"]["paths"]
    build_ids = split["splits"]["build"]["ids"]
    cal_paths = split["splits"]["calibration"]["paths"]
    n_cal = len(cal_paths)
    is_mvtec = dataset == "mvtec_ad"
    device = start_device()

    # 1. Hybrid .zip banks
    missing_hyb = [m for m in HYBRID_MODELS if existing_hybrid_bank_path(dataset, category, m) is None]
    if missing_hyb and dataset != "mvtec_ad":
        with torch.inference_mode():
            encoder = encoders("hybrid-agreement", device, ENCODERS_DIR, low_memory=True)
            cal_feats = extract_hybrid_test_features(cal_paths, encoder, device, full_frame_views)
            pools_s = sample_pools_multiseed_fullframe(build_paths, encoder, device, (0,))[0]
            raw_banks = {}
            for head, features in pools_s.items():
                wrn_flag = head in ("fine", "coarse")
                selected = coreset(features, min(len(features), 740 if wrn_flag else 1024), 0)
                raw_banks[head] = fit_bank(features, selected, 4, unsigned=wrn_flag).serialize()

            base_scorers = {
                "fine": Scorer(raw_banks["fine"], DENSE, device, (56, 56)),
                "coarse": Scorer(raw_banks["coarse"], IMAGE, device, (28, 28)),
                "mid": CosineBank(raw_banks["mid"], device, npz=True),
                "deep": CosineBank(raw_banks["deep"], device, npz=True),
            }
            cal_raw_base = {}
            grids = {"fine": 56 * 56, "coarse": 28 * 28, "mid": 28 * 28, "deep": 28 * 28}
            for head in HEADS:
                per_img = grids[head]
                parts = []
                for s_i in range(0, n_cal, 16):
                    e_i = min(n_cal, s_i + 16)
                    sl = cal_feats[head][s_i * per_img : e_i * per_img].to(device=device, dtype=torch.float32)
                    parts.append(base_scorers[head].raw(sl) if head in ("fine", "coarse") else base_scorers[head].scores(sl))
                cal_raw_base[head] = torch.cat(parts)
            raw_banks["coarse"] = add_spatial_coarse(raw_banks["coarse"], cal_raw_base["coarse"])
            base_scorers["coarse"] = Scorer(raw_banks["coarse"], IMAGE, device, (28, 28))

            hcm_payload = serialize_hybrid_fullframe("hybrid-compact-mid", raw_banks, cal_raw_base, base_scorers, compact=False)
            compact_payload = serialize_hybrid_fullframe("hybrid-agreement", raw_banks, cal_raw_base, base_scorers, compact=True)
            fc_payload = package_trial(compact_payload, {}, {}, "fine-context")
            baseline = Predictor(compact_payload, "hybrid-agreement", device)
            mix_pools = normal_pool_seeded(build_paths, encoder, device, 0, full_frame_views)
            fitted_xz, rep_scorers = replacement_heads_seeded(compact_payload, mix_pools, ["mix-dino", "mix-all"], device, 0)
            cal_raw = score_raw_split_feats(baseline, rep_scorers, cal_feats, device, n_cal)
            mix_dino_payload = assemble(compact_payload, fitted_xz, ENSEMBLE_METHODS["mix-dino"], cal_raw, baseline, rep_scorers)
            mix_all_payload = assemble(compact_payload, fitted_xz, ENSEMBLE_METHODS["mix-all"], cal_raw, baseline, rep_scorers)

            head_kr = {h: (HEAD_SPECS[h].K, HEAD_SPECS[h].R) for h in HEADS}
            cg_pools, _ = build_normal_pool(build_paths, build_ids, encoder, device, 0, preprocess=full_frame_views)
            scales = {h: compute_scale(cg_pools[h], HEAD_SPECS[h].unsigned) for h in HEADS}
            centroids_map = {h: fit_centroids(cg_pools[h], HEAD_SPECS[h].K, 0, ema=True) for h in HEADS}
            head_xz, head_raw_npz = {}, {}
            for h in HEADS:
                spec = HEAD_SPECS[h]
                K, R = head_kr[h]
                c_fp = centroids_map[h] if K > 0 else None
                sel_ids, _ = select_coreset(cg_pools[h], c_fp, R, 0, "B+C+D", scales[h], spec.unsigned, spec.metric)
                raw_npz, xz_bytes, _ = pack_head_bank(h, c_fp, cg_pools[h][sel_ids], scales[h], spec.unsigned, cal_feats[h], device)
                head_xz[h] = xz_bytes
                head_raw_npz[h] = raw_npz
            cg_payload, _ = assemble_zip_archive(head_xz, head_raw_npz, cal_feats, device)

            for name, data in {
                "hybrid-compact-mid": hcm_payload,
                "hybrid-agreement-compact": compact_payload,
                "compact__fine-context": fc_payload,
                "mix-dino": mix_dino_payload,
                "mix-all": mix_all_payload,
                "cg-mix-b+c+d": cg_payload,
            }.items():
                target = dest_dir / f"{name}.zip"
                if not target.exists():
                    target.write_bytes(data)
        del encoder, cal_feats, pools_s, baseline
        torch.cuda.empty_cache()

    # 2. SubspaceAD FP16 banks
    from run_training_free_sota import (
        extract_dinov2_tokens,
        farthest_first_coreset,
        fit_subspacead_pca,
        pack_int4_cosine_bank,
        serialized_npz_bytes,
    )
    tf_dino = make_tf((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
    sub_specs = (
        ("subspacead-s14-reg-ev99", "vit_small_patch14_reg4_dinov2.lvd142m", 0.99, None),
        ("subspacead-s14-reg-k48", "vit_small_patch14_reg4_dinov2.lvd142m", None, 48),
        ("subspacead-b14-reg-ev99", "vit_base_patch14_reg4_dinov2.lvd142m", 0.99, None),
    )
    if any(not (dest_dir / f"{m}.pt").exists() for m, _, _, _ in sub_specs):
        with torch.inference_mode():
            tok_cache = {}
            for mdl_name, timm_name, ev_ratio, k_cap in sub_specs:
                tgt = dest_dir / f"{mdl_name}.pt"
                if tgt.exists():
                    continue
                if timm_name not in tok_cache:
                    bb = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True).eval().to(device)
                    toks, grid = extract_dinov2_tokens(build_paths, bb, tf_dino, [5, 6, 7, 8], "mean", device, norm=False)
                    tok_cache[timm_name] = (toks, grid)
                    del bb
                    torch.cuda.empty_cache()
                toks, grid = tok_cache[timm_name]
                mu, comp, _ = fit_subspacead_pca(toks, ev_ratio, k_cap, device)
                mu_np = mu.cpu().numpy().astype(np.float16)
                comp_np = comp.cpu().numpy().astype(np.float16)
                art_fp16 = serialized_npz_bytes({"mu": mu_np, "components": comp_np}, compressed=True)
                torch.save({
                    "mu": torch.from_numpy(mu_np),
                    "comp": torch.from_numpy(comp_np),
                    "grid": grid,
                    "art_bytes": int(art_fp16),
                }, tgt)
                del mu, comp
            tok_cache.clear()
            torch.cuda.empty_cache()

    # 3. AnomalyDINO full + submb banks
    ad_full = dest_dir / "anomalydino-b14-reg4.pt"
    ad_sub = dest_dir / "anomalydino-b14-reg4-submb.pt"
    if not ad_full.exists() or not ad_sub.exists():
        with torch.inference_mode():
            bb = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval().to(device)
            build_tok, grid = extract_dinov2_tokens(build_paths, bb, tf_dino, [11], "last", device, norm=True, l2_normalize=True)
            del bb
            torch.cuda.empty_cache()
            if not ad_full.exists():
                bank = build_tok.reshape(-1, build_tok.shape[-1]).half().cpu()
                torch.save({"bank": bank, "grid": grid, "art_bytes": int(bank.numel() * 2)}, ad_full)
                del bank
            if not ad_sub.exists():
                flat_cpu = build_tok.reshape(-1, build_tok.shape[-1])
                rng = np.random.default_rng(0)
                idx = torch.as_tensor(np.sort(rng.choice(len(flat_cpu), min(len(flat_cpu), 16384), replace=False)), dtype=torch.long)
                pool = flat_cpu[idx].to(device)
                sel = farthest_first_coreset(pool, min(len(pool), 512), seed=0)
                dec, xz_bytes = pack_int4_cosine_bank(pool[sel])
                torch.save({"bank": dec.half().cpu(), "grid": grid, "art_bytes": int(len(xz_bytes))}, ad_sub)
                del pool, sel, dec
            del build_tok
            torch.cuda.empty_cache()

    # 4. RAD-DINOv3 bank
    rad_p = dest_dir / "rad-dinov3-b16.pt"
    if not rad_p.exists():
        tf_rad = make_tf((512, 512) if is_mvtec else (448, 448), (448, 448) if is_mvtec else None)
        with torch.inference_mode():
            rad = RadModel(
                backbone="vit_base_patch16_dinov3", pre_trained=True, layers=[3, 6, 9, 11],
                k_image=min(150, len(build_paths)), use_positional_bank=True, pos_radius=1,
                max_ratio=0.01, bank_dtype=torch.float16,
            ).to(device)
            rad.train()
            for s in range(0, len(build_paths), 16):
                imgs = []
                for p in build_paths[s : s + 16]:
                    with Image.open(p) as im:
                        imgs.append(tf_rad(im.convert("RGB")))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = rad(torch.stack(imgs, dim=0).to(device))
            rad.build_memory_bank()
            art_bytes = int(rad.cls_banks.numel() * rad.cls_banks.element_size() + rad.patch_banks.numel() * rad.patch_banks.element_size())
            torch.save({
                "cls_banks": rad.cls_banks.half().cpu(),
                "patch_banks": rad.patch_banks.half().cpu(),
                "bank_grid": rad.bank_grid.cpu(),
                "k_image": int(rad.k_image),
                "art_bytes": art_bytes,
            }, rad_p)
            del rad
            torch.cuda.empty_cache()


def build_infer_bundle(dataset: str, category: str, model_name: str, device: torch.device):
    split = load_split_any(dataset, category)
    test_paths = split["splits"]["test"]["paths"]
    is_mvtec = dataset == "mvtec_ad"
    cache_dir = BANK_CACHE_DIR / dataset / category

    # 1. Hybrid / CG-Mix models (FP16 dual encoder: WRN50-L1+L2 FP16 + DINOv2-ViT-S/14 FP16)
    if model_name in HYBRID_MODELS:
        pp = views if is_mvtec else full_frame_views
        enc = encoders("hybrid-agreement", device, ENCODERS_DIR, low_memory=True)
        enc_vram = torch.cuda.memory_allocated(device)
        wrn, dino = enc
        bank_path = existing_hybrid_bank_path(dataset, category, model_name)
        payload = bank_path.read_bytes()
        is_trial = model_name == "compact__fine-context"
        mdl = TrialPredictor(payload, device) if is_trial else Predictor(
            payload, "hybrid-compact-mid" if model_name == "hybrid-compact-mid" else "hybrid-agreement", device
        )
        head_vram = torch.cuda.memory_allocated(device) - enc_vram

        low0, high0 = pp(test_paths[0])
        low_gpu = low0.unsqueeze(0).to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
        high_gpu = high0.unsqueeze(0).to(device=device, dtype=torch.float16)

        if is_trial:
            def fwd_fn():
                fine, coarse = compact_wrn_embeddings(wrn(low_gpu), mdl.interpolation_channels)
                raw = {"fine": mdl.raw_head("fine", fine), "coarse": mdl.raw_head("coarse", coarse)}
                del fine, coarse
                feats = dino.get_intermediate_layers(high_gpu, n=(5, 11), norm=True)
                middle, final = (F.normalize(b.float(), dim=-1).flatten(0, 1) for b in feats)
                mid = F.normalize(middle * 0.70 + final * 0.30, dim=1)
                deep = F.normalize(middle * 0.25 + final * 0.75, dim=1)
                raw.update(mid=mdl.raw_head("mid", mid), deep=mdl.raw_head("deep", deep))
                additional = {} if mdl.foundation is None else mdl.foundation.scores(mid, deep)
                del mid, deep, middle, final, feats
                images, maps = scorer_components(mdl, raw, (224, 224))
                for head, rows in additional.items():
                    images[head], maps[head] = extra_components(rows, mdl.parameters[head], (224, 224))
                return fuse(mdl.policy, images, maps)

            def e2e_fn(p: Path):
                return predict_trial(p, mdl, enc, device, preprocess=pp)
        elif model_name == "hybrid-compact-mid":
            def fwd_fn():
                fine, coarse = compact_wrn_embeddings(wrn(low_gpu))
                raw = {"fine": mdl.raw_head("fine", fine)}
                del fine, coarse
                feats = dino.get_intermediate_layers(high_gpu, n=(5, 11), norm=True)
                middle, final = (F.normalize(b.float(), dim=-1).flatten(0, 1) for b in feats)
                mid = F.normalize(middle * 0.70 + final * 0.30, dim=1)
                raw["mid"] = mdl.raw_head("mid", mid)
                del mid, middle, final, feats
                return mdl.predict(raw)

            def e2e_fn(p: Path):
                low, high = pp(p)
                fine, coarse = compact_wrn_embeddings(encode_tensors(low.unsqueeze(0), wrn, device, True))
                raw = {"fine": mdl.raw_head("fine", fine)}
                del fine, coarse
                mid, _ = encode_dino(high.unsqueeze(0), dino, device)
                raw["mid"] = mdl.raw_head("mid", mid)
                images, maps = mdl.predict(raw)
                return images.cpu().numpy(), maps.cpu().numpy()
        else:
            def fwd_fn():
                fine, coarse = compact_wrn_embeddings(wrn(low_gpu))
                raw = {"fine": mdl.raw_head("fine", fine), "coarse": mdl.raw_head("coarse", coarse)}
                del fine, coarse
                feats = dino.get_intermediate_layers(high_gpu, n=(5, 11), norm=True)
                middle, final = (F.normalize(b.float(), dim=-1).flatten(0, 1) for b in feats)
                mid = F.normalize(middle * 0.70 + final * 0.30, dim=1)
                deep = F.normalize(middle * 0.25 + final * 0.75, dim=1)
                raw.update(mid=mdl.raw_head("mid", mid), deep=mdl.raw_head("deep", deep))
                del mid, deep, middle, final, feats
                return mdl.predict(raw)

            def e2e_fn(p: Path):
                return predict_compact(p, mdl, wrn, dino, device, preprocess=pp)

        return test_paths, fwd_fn, e2e_fn, len(payload), enc_vram, head_vram

    # 2. SubspaceAD family (matched FP16)
    if model_name.startswith("subspacead-"):
        timm_name = "vit_base_patch14_reg4_dinov2.lvd142m" if "b14" in model_name else "vit_small_patch14_reg4_dinov2.lvd142m"
        tf = make_tf((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
        bb = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True).eval().half().to(device)
        enc_vram = torch.cuda.memory_allocated(device)
        saved = torch.load(cache_dir / f"{model_name}.pt", map_location="cpu", weights_only=False)
        mu = saved["mu"].to(device=device, dtype=torch.float16)
        comp = saved["comp"].to(device=device, dtype=torch.float16)
        h_p, w_p = saved["grid"]
        art_bytes = int(saved["art_bytes"])
        head_vram = torch.cuda.memory_allocated(device) - enc_vram
        num_prefix = getattr(bb, "num_prefix_tokens", 1)

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def score_tensor(x_in: torch.Tensor):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, inter = bb.forward_intermediates(x_in, indices=[5, 6, 7, 8], norm=False, output_fmt="NLC")
            feats = [f if f.shape[1] == h_p * w_p else f[:, num_prefix:, :] for f in inter]
            tok = torch.stack(feats, dim=0).mean(dim=0).reshape(-1, comp.shape[0]).half()
            x0 = tok - mu
            recon = ((x0 @ comp) @ comp.T) + mu
            err = (tok - recon).float().square().sum(dim=1).reshape(1, 1, h_p, w_p)
            m224 = gaussian_blur_cv2_style(F.interpolate(err, (224, 224), mode="bilinear", align_corners=False).squeeze(1))
            flat = m224.flatten(1)
            return flat.topk(max(1, int(round(flat.shape[1] * 0.01))), dim=1).values.mean(dim=1), m224

        def fwd_fn():
            return score_tensor(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            sc, mp = score_tensor(x)
            return sc.cpu(), mp.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    # 3. AnomalyDINO-B14-Reg4 & Sub-MB (matched FP16)
    if model_name in ("anomalydino-b14-reg4", "anomalydino-b14-reg4-submb"):
        tf = make_tf((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
        bb = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval().half().to(device)
        enc_vram = torch.cuda.memory_allocated(device)
        saved = torch.load(cache_dir / f"{model_name}.pt", map_location="cpu", weights_only=False)
        bank = saved["bank"].to(device=device, dtype=torch.float16)
        h_p, w_p = saved["grid"]
        art_bytes = int(saved["art_bytes"])
        head_vram = torch.cuda.memory_allocated(device) - enc_vram
        num_prefix = getattr(bb, "num_prefix_tokens", 1)

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def score_tensor(x_in: torch.Tensor):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, inter = bb.forward_intermediates(x_in, indices=[11], norm=True, output_fmt="NLC")
            f = inter[-1]
            if f.shape[1] != h_p * w_p:
                f = f[:, num_prefix:, :]
            q = F.normalize(f.float().reshape(-1, bank.shape[-1]), dim=-1).half()
            best = torch.full((len(q),), -1.0, device=device, dtype=torch.float32)
            for chunk in bank.split(16384):
                best = torch.maximum(best, (q @ chunk.T).amax(dim=1).float())
            dist = (1.0 - best).clamp_min_(0.0).reshape(1, 1, h_p, w_p)
            m224 = gaussian_blur_cv2_style(F.interpolate(dist, (224, 224), mode="bilinear", align_corners=False).squeeze(1))
            flat = m224.flatten(1)
            return flat.topk(max(1, int(round(flat.shape[1] * 0.01))), dim=1).values.mean(dim=1), m224

        def fwd_fn():
            return score_tensor(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            sc, mp = score_tensor(x)
            return sc.cpu(), mp.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    # 4. RAD-DINOv3-B16 (matched FP16)
    if model_name == "rad-dinov3-b16":
        tf = make_tf((512, 512) if is_mvtec else (448, 448), (448, 448) if is_mvtec else None)
        saved = torch.load(cache_dir / "rad-dinov3-b16.pt", map_location="cpu", weights_only=False)
        rad = RadModel(
            backbone="vit_base_patch16_dinov3", pre_trained=True, layers=[3, 6, 9, 11],
            k_image=saved["k_image"], use_positional_bank=True, pos_radius=1,
            max_ratio=0.01, bank_dtype=torch.float16,
        ).eval().half().to(device)
        enc_vram = torch.cuda.memory_allocated(device)
        rad.cls_banks = saved["cls_banks"].to(device=device, dtype=torch.float16)
        rad.patch_banks = saved["patch_banks"].to(device=device, dtype=torch.float16)
        rad.bank_grid = saved["bank_grid"].to(device=device)
        head_vram = torch.cuda.memory_allocated(device) - enc_vram
        art_bytes = int(saved["art_bytes"])

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def fwd_fn():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return rad(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = rad(x)
            return out.pred_score.cpu(), out.anomaly_map.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    # 5. Trainable SOTA (matched FP16)
    if model_name in ("dinomaly-s14-reg4", "dinomaly-b14-reg4"):
        tf = make_tf((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
        enc_name = "vit_small_patch14_reg4_dinov2" if "s14" in model_name else "vit_base_patch14_reg4_dinov2"
        mdl = DinomalyModel(encoder_name=enc_name, bottleneck_dropout=0.2, decoder_depth=8)
        ckpt = CKPT_DIR / f"{dataset}__{model_name}.pt"
        trainable = torch.nn.ModuleList([mdl.bottleneck, mdl.decoder])
        trainable.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        mdl = mdl.eval().half().to(device)
        enc_vram = sum(p.numel() * p.element_size() for p in mdl.encoder.parameters())
        head_vram = sum(p.numel() * p.element_size() for p in trainable.parameters())
        art_bytes = ckpt.stat().st_size

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def fwd_fn():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return mdl(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mdl(x)
            return out.pred_score.cpu(), out.anomaly_map.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    if model_name == "inp-former-b14-reg4":
        tf = make_tf((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)
        mdl = InpFormerModel(encoder_name="vit_base_patch14_reg4_dinov2", inp_num=6, remove_class_token=True)
        ckpt = CKPT_DIR / f"{dataset}__{model_name}.pt"
        trainable = torch.nn.ModuleList([mdl.bottleneck, mdl.decoder, mdl.aggregation, mdl.prototype_token])
        trainable.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        mdl = mdl.eval().half().to(device)
        enc_vram = sum(p.numel() * p.element_size() for p in mdl.encoder.parameters())
        head_vram = sum(p.numel() * p.element_size() for p in trainable.parameters())
        art_bytes = ckpt.stat().st_size

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def fwd_fn():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return mdl(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mdl(x)
            return out.pred_score.cpu(), out.anomaly_map.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    if model_name in ("rd4ad-wrn50", "rd4ad-wrn50-200ep"):
        tf = make_tf((256, 256), None, bicubic=False)
        mdl = ReverseDistillationModel(
            backbone="wide_resnet50_2", input_size=(256, 256), layers=("layer1", "layer2", "layer3"),
            anomaly_map_mode=AnomalyMapGenerationMode.MULTIPLY, pre_trained=True,
        )
        ckpt = CKPT_DIR / f"{dataset}__{model_name}__{category}.pt"
        trainable = torch.nn.ModuleList([mdl.bottleneck, mdl.decoder])
        trainable.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        mdl = mdl.eval().half().to(device)
        enc_vram = sum(p.numel() * p.element_size() for p in mdl.encoder.parameters())
        head_vram = sum(p.numel() * p.element_size() for p in trainable.parameters())
        art_bytes = ckpt.stat().st_size

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def fwd_fn():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return mdl(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mdl(x)
            return out.pred_score.cpu(), out.anomaly_map.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    if model_name == "supersimplenet-wrn50":
        tf = make_tf((256, 256), None, bicubic=False)
        mdl = SupersimplenetModel(
            perlin_threshold=0.2, backbone="wide_resnet50_2.tv_in1k", layers=["layer2", "layer3"],
            stop_grad=True, adapt_cls_features=False,
        )
        ch = mdl.adaptor.projection.in_channels
        mdl.adaptor = FeatureAdapter(ch)
        mdl.segdec = SegmentationDetectionModule(channel_dim=ch, stop_grad=True)
        ckpt = CKPT_DIR / f"{dataset}__{model_name}__{category}.pt"
        trainable = torch.nn.ModuleList([mdl.adaptor, mdl.segdec])
        trainable.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        mdl = mdl.eval().half().to(device)
        enc_vram = sum(p.numel() * p.element_size() for p in mdl.feature_extractor.parameters())
        head_vram = sum(p.numel() * p.element_size() for p in trainable.parameters())
        art_bytes = ckpt.stat().st_size

        with Image.open(test_paths[0]) as im:
            x_gpu = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)

        def fwd_fn():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return mdl(x_gpu)

        def e2e_fn(p: Path):
            with Image.open(p) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mdl(x)
            return out.pred_score.cpu(), out.anomaly_map.cpu()

        return test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram

    # 6. Multiscale-Subspace family (v1 and v2, matched FP16)
    if model_name in MULTISCALE_MODELS:
        from multiscale_subspace import (
            ARCH_SPECS, SIZES, V3_FILE, V3_SIZE,
            Detector as MsDetector, load_encoder as load_ms_encoder,
            views as ms_views, views_device as ms_views_device,
        )
        arch = "s14" if model_name.endswith("-s14") else "b14"
        is_dual = model_name.endswith("-dual")
        ms_dirs = {
            "multiscale-subspace-s14": {"mvtec_ad": "multiscale-subspace-s14-mvtec", "visa": "multiscale-subspace-s14", "kolektor_sdd2": "multiscale-subspace-s14-kolektor"},
            "multiscale-subspace-b14": {"mvtec_ad": "multiscale-subspace-mvtec", "visa": "multiscale-subspace", "kolektor_sdd2": "multiscale-subspace-kolektor"},
            "multiscale-subspace-dual": {"mvtec_ad": "multiscale-subspace-mvtec-dual", "visa": "multiscale-subspace-dual", "kolektor_sdd2": "multiscale-subspace-kolektor-dual"},
            "multiscale-subspace-v2-s14": {"mvtec_ad": "multiscale-subspace-v2-s14-mvtec", "visa": "multiscale-subspace-v2-s14", "kolektor_sdd2": "multiscale-subspace-v2-s14-kolektor"},
            "multiscale-subspace-v2-b14": {"mvtec_ad": "multiscale-subspace-v2-mvtec", "visa": "multiscale-subspace-v2", "kolektor_sdd2": "multiscale-subspace-v2-kolektor"},
            "multiscale-subspace-v2-dual": {"mvtec_ad": "multiscale-subspace-v2-mvtec-dual", "visa": "multiscale-subspace-v2-dual", "kolektor_sdd2": "multiscale-subspace-v2-kolektor-dual"},
        }
        bank_dir = HYBRID_DIR / "outputs" / ms_dirs[model_name][dataset] / "seed0" / category
        meta = json.loads((bank_dir / "metrics.json").read_text(encoding="utf-8"))
        payload = (bank_dir / "bank.zip").read_bytes()
        enc_dir = HYBRID_DIR / "models" / "encoders-subspace"
        enc = load_ms_encoder(enc_dir / ARCH_SPECS[arch]["encoder_file"], device, meta["encoder_sha256"], arch=arch)
        extra = load_ms_encoder(enc_dir / V3_FILE, device, meta["v3_sha256"], v3=True) if is_dual else None
        enc_vram = torch.cuda.memory_allocated(device)
        mdl = MsDetector(payload, device)
        head_vram = torch.cuda.memory_allocated(device) - enc_vram
        sizes = (*SIZES, V3_SIZE) if is_dual else SIZES
        pp = "center-crop" if is_mvtec else "full-frame"
        batch_gpu = [x[None].to(device=device, dtype=torch.float16) for x in ms_views(test_paths[0], sizes, pp)]

        def fwd_fn():
            return mdl.predict(batch_gpu, enc, device, extra)

        def e2e_fn(p: Path):
            b = [x[None] for x in ms_views_device(p, sizes, pp, device)]
            sc, mp = mdl.predict(b, enc, device, extra)
            return sc.cpu(), mp.cpu()

        return test_paths, fwd_fn, e2e_fn, len(payload), enc_vram, head_vram

    raise ValueError(f"Unknown model: {model_name}")


def run_worker(args):
    dest = OUT_DIR / f"{args.dataset}__{args.category}__{args.model}__trial{args.trial}.json"
    if dest.exists():
        return
    device = start_device()
    with torch.inference_mode():
        test_paths, fwd_fn, e2e_fn, art_bytes, enc_vram, head_vram = build_infer_bundle(
            args.dataset, args.category, args.model, device
        )

        # Protocol 1: Pure GPU Forward (Batch-1, 30 warmup + 100 timed iterations)
        for _ in range(30):
            _ = fwd_fn()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        fwd_timings = []
        for _ in range(100):
            t0 = perf_counter()
            _ = fwd_fn()
            torch.cuda.synchronize(device)
            fwd_timings.append(1000.0 * (perf_counter() - t0))
        fwd_vram_peak = int(torch.cuda.max_memory_allocated(device))
        fwd_total_ms = float(np.sum(fwd_timings))

        # Protocol 2: End-to-End from Disk Path (10 warmup + 50 timed iterations)
        for i in range(10):
            _ = e2e_fn(test_paths[i % len(test_paths)])
        torch.cuda.synchronize(device)
        e2e_timings = []
        with measure(device) as mem:
            for i in range(50):
                t0 = perf_counter()
                _ = e2e_fn(test_paths[i % len(test_paths)])
                torch.cuda.synchronize(device)
                e2e_timings.append(1000.0 * (perf_counter() - t0))
        e2e_total_ms = float(np.sum(e2e_timings))

    row = {
        "dataset": args.dataset,
        "category": args.category,
        "model": args.model,
        "precision": "fp16",
        "trial": args.trial,
        "backend": f"PyTorch {torch.__version__} CUDA ({torch.cuda.get_device_name(0)})",
        "artifact_bytes": art_bytes,
        "encoder_vram_bytes": enc_vram,
        "head_or_bank_vram_bytes": head_vram,
        "fwd_p50_ms": float(np.median(fwd_timings)),
        "fwd_p95_ms": float(np.percentile(fwd_timings, 95)),
        "fwd_mean_ms": float(np.mean(fwd_timings)),
        "fwd_throughput_ips": float(100.0 / (fwd_total_ms / 1000.0)),
        "fwd_vram_peak_bytes": fwd_vram_peak,
        "e2e_p50_ms": float(np.median(e2e_timings)),
        "e2e_p95_ms": float(np.percentile(e2e_timings, 95)),
        "e2e_mean_ms": float(np.mean(e2e_timings)),
        "e2e_throughput_ips": float(50.0 / (e2e_total_ms / 1000.0)),
        "infer_vram_peak_bytes": mem.get("vram_peak_bytes", fwd_vram_peak),
        "infer_rss_peak_bytes": mem.get("rss_peak_bytes", 0),
    }
    save_json(dest, row)
    print(
        f"[FP16 t{args.trial}] {args.dataset:13s} | {args.category:8s} | {args.model:26s} | "
        f"fwd_p50={row['fwd_p50_ms']:5.2f}ms | e2e_p50={row['e2e_p50_ms']:5.2f}ms | "
        f"VRAM={row['fwd_vram_peak_bytes']/1048576:6.1f}MiB | RSS={row['infer_rss_peak_bytes']/1048576:6.1f}MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--prepare-banks", action="store_true")
    parser.add_argument("--dataset", default="mvtec_ad")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--model", default="hybrid-agreement-compact")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return
    if args.prepare_banks:
        ensure_all_bank_caches(args.dataset, args.category)
        return

    targets = [
        ("mvtec_ad", "bottle"),
        ("mvtec_ad", "screw"),
        ("kolektor_sdd2", "kolektor"),
        ("visa", "candle"),
    ]
    selected_models = tuple(args.models) if args.models else ALL_19_MODELS
    if any(m not in MULTISCALE_MODELS and not m.startswith(("rd4ad", "supersimplenet", "dinomaly", "inp-former")) for m in selected_models):
        for ds, cat in targets:
            subprocess.run([sys.executable, __file__, "--prepare-banks", "--dataset", ds, "--category", cat], check=True)

    jobs = [(ds, cat, mdl) for ds, cat in targets for mdl in selected_models]
    for ds, cat, mdl in jobs:
        for tr in range(args.trials):
            dest = OUT_DIR / f"{ds}__{cat}__{mdl}__trial{tr}.json"
            if dest.exists():
                continue
            cmd = [
                sys.executable, __file__, "--worker",
                "--dataset", ds, "--category", cat, "--model", mdl, "--trial", str(tr),
            ]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
