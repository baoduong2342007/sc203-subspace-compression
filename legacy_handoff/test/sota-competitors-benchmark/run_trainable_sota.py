"""Train and evaluate 2024-2025 trainable SOTA models under the locked SC203 protocol."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

from common import (
    BTAD_CATEGORIES,
    CATEGORIES,
    ROOT,
    VISA_CATEGORIES,
    evaluate_predictions,
    load_btad_split,
    load_kolektor_split,
    load_mvtec_split,
    load_visa_split,
    save_json,
    setup_anomalib_paths,
    start_device,
)

setup_anomalib_paths()

from anomalib.models.image.dinomaly.components import StableAdamW, WarmCosineScheduler  # noqa: E402
from anomalib.models.image.dinomaly.torch_model import DinomalyModel  # noqa: E402
from anomalib.models.image.inp_former.torch_model import InpFormerModel  # noqa: E402
from anomalib.models.image.reverse_distillation.anomaly_map import AnomalyMapGenerationMode  # noqa: E402
from anomalib.models.image.reverse_distillation.components import get_bottleneck_layer  # noqa: E402
from anomalib.models.image.reverse_distillation.loss import ReverseDistillationLoss  # noqa: E402
from anomalib.models.image.reverse_distillation.torch_model import ReverseDistillationModel  # noqa: E402
from anomalib.models.image.supersimplenet.loss import SSNLoss  # noqa: E402
from anomalib.models.image.supersimplenet.torch_model import SupersimplenetModel  # noqa: E402
from metrics_ext import ExtendedLocalization  # noqa: E402

OUT_DIR = ROOT / "outputs" / "trainable_sota"
CKPT_DIR = ROOT / "checkpoints"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_transform(resize_hw: tuple[int, int], crop_hw: tuple[int, int] | None):
    ops = [
        ToImage(),
        Resize(resize_hw, interpolation=InterpolationMode.BICUBIC if crop_hw else InterpolationMode.BILINEAR, antialias=True),
    ]
    if crop_hw is not None:
        ops.append(CenterCrop(crop_hw))
    ops.extend([
        ToDtype(torch.float32, scale=True),
        Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return Compose(ops)


def preload_images(paths: list[Path], transform) -> torch.Tensor:
    """Decode and preprocess deterministic images in parallel into CPU float16 tensor."""
    def _load(p: Path) -> torch.Tensor:
        with Image.open(p) as im:
            return transform(im.convert("RGB")).half()

    with ThreadPoolExecutor(max_workers=6) as ex:
        items = list(ex.map(_load, paths))
    return torch.stack(items, dim=0)


def init_transformer_trainable(modules: torch.nn.ModuleList) -> None:
    for m in modules.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                torch.nn.init.constant_(m.weight, 1.0)


def state_dict_bytes(modules: list[torch.nn.Module] | torch.nn.ModuleList, half: bool = False) -> int:
    sd = {}
    for idx, mod in enumerate(modules):
        for k, v in mod.state_dict().items():
            sd[f"{idx}.{k}"] = v.detach().cpu().half() if (half and v.is_floating_point()) else v.detach().cpu()
    buf = BytesIO()
    torch.save(sd, buf)
    return len(buf.getvalue())


def save_trainable_ckpt(path: Path, modules: torch.nn.ModuleList) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(modules.state_dict(), path)


def eval_end_to_end(model: torch.nn.Module, test_paths: list[Path], transform, device: torch.device, batch_size: int = 16):
    model.eval()
    test_imgs = preload_images(test_paths, transform)
    scores_all, maps_all = [], []
    with torch.no_grad():
        for start in range(0, len(test_imgs), batch_size):
            x = test_imgs[start : start + batch_size].to(device=device, dtype=torch.float32)
            out = model(x)
            scores_all.append(out.pred_score.detach().cpu())
            m224 = F.interpolate(out.anomaly_map.detach().float(), size=(224, 224), mode="bilinear", align_corners=False).squeeze(1)
            maps_all.append(m224.cpu())
    del test_imgs
    return torch.cat(scores_all, dim=0), torch.cat(maps_all, dim=0)


def select_unified_build_paths(splits_by_cat: dict[str, dict], cats: list[str], max_total: int = 3600, max_per_cat: int = 300) -> list[Path]:
    """Deterministically cap unified ViT build pool at ~3,600 images on large multi-class datasets."""
    total = sum(len(splits_by_cat[c]["splits"]["build"]["paths"]) for c in cats)
    if total <= max_total:
        return [p for c in cats for p in splits_by_cat[c]["splits"]["build"]["paths"]]
    rng = np.random.default_rng(0)
    sampled = []
    for c in cats:
        c_paths = splits_by_cat[c]["splits"]["build"]["paths"]
        if len(c_paths) > max_per_cat:
            take = np.sort(rng.choice(len(c_paths), max_per_cat, replace=False))
            sampled.extend(c_paths[i] for i in take)
        else:
            sampled.extend(c_paths)
    return sampled


# ---------------------------------------------------------------------------
# Dinomaly (S14 & B14) & INP-Former (B14) — CPU RAM bfloat16 cache
# ---------------------------------------------------------------------------

def train_and_eval_dinomaly(
    model_tag: str,
    encoder_name: str,
    dataset_name: str,
    splits_by_cat: dict[str, dict],
    total_steps: int,
    device: torch.device,
) -> list[dict]:
    cats = list(splits_by_cat.keys())
    pending = [c for c in cats if not (OUT_DIR / dataset_name / model_tag / f"{c}.json").exists()]
    ckpt_path = CKPT_DIR / f"{dataset_name}__{model_tag}.pt"
    if not pending and ckpt_path.exists():
        return [json.loads((OUT_DIR / dataset_name / model_tag / f"{c}.json").read_text(encoding="utf-8")) for c in cats]

    is_mvtec = dataset_name == "mvtec_ad"
    transform = make_transform((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)

    torch.manual_seed(0)
    model = DinomalyModel(encoder_name=encoder_name, bottleneck_dropout=0.2, decoder_depth=8).to(device)
    for p in model.parameters():
        p.requires_grad = False
    trainable = torch.nn.ModuleList([model.bottleneck, model.decoder])
    for p in trainable.parameters():
        p.requires_grad = True
    model.encoder.eval()
    init_transformer_trainable(trainable)
    bb_bytes = sum(p.numel() * 2 for p in model.encoder.parameters())

    if ckpt_path.exists() and len(pending) < len(cats):
        trainable.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        meta = json.loads((CKPT_DIR / f"{dataset_name}__{model_tag}.meta.json").read_text(encoding="utf-8"))
        build_seconds = meta["build_seconds"]
        build_vram = meta["build_vram_peak_bytes"]
    else:
        build_paths = select_unified_build_paths(splits_by_cat, cats)
        n_imgs = len(build_paths)
        micro_bs = 4 if "vit_base" in encoder_name else 8
        grad_accum = 16 // micro_bs
        print(f"[{dataset_name}] {model_tag}: benchmarking {n_imgs} build images (micro_bs={micro_bs}, accum={grad_accum})...", flush=True)
        bench_imgs = preload_images(build_paths[: min(128, n_imgs)], transform)

        opt = StableAdamW(
            [{"params": trainable.parameters()}],
            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-8,
        )
        sched = WarmCosineScheduler(opt, base_value=2e-3, final_value=2e-4, total_iters=total_steps, warmup_iters=100)

        # Measure exact end-to-end step timing & peak VRAM
        model.train()
        model.encoder.eval()
        rng = np.random.default_rng(0)
        for step in range(2):
            opt.zero_grad()
            for _ in range(grad_accum):
                idx = rng.integers(0, len(bench_imgs), size=micro_bs)
                bx = bench_imgs[idx].to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(bx, global_step=step) / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 0.1)
            opt.step()
            sched.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_bench0 = perf_counter()
        for step in range(2, 7):
            opt.zero_grad()
            for _ in range(grad_accum):
                idx = rng.integers(0, len(bench_imgs), size=micro_bs)
                bx = bench_imgs[idx].to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(bx, global_step=step) / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 0.1)
            opt.step()
            sched.step()
        torch.cuda.synchronize(device)
        sec_per_step = (perf_counter() - t_bench0) / 5.0
        build_vram = int(torch.cuda.max_memory_allocated(device))
        build_seconds = float(sec_per_step * total_steps)
        print(f"[{dataset_name}] {model_tag}: end-to-end {sec_per_step:.3f}s/step -> est {build_seconds/60:.2f} min, VRAM={build_vram/1048576:.1f} MiB", flush=True)

        # Fresh init + CPU RAM bfloat16 cache of deterministic frozen encoder outputs (streamed in chunks)
        torch.manual_seed(0)
        init_transformer_trainable(trainable)
        opt = StableAdamW(
            [{"params": trainable.parameters()}],
            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-8,
        )
        sched = WarmCosineScheduler(opt, base_value=2e-3, final_value=2e-4, total_iters=total_steps, warmup_iters=100)

        with torch.no_grad():
            feats = model.encoder(bench_imgs[:1].to(device=device, dtype=torch.float32))
            efs = [feats[f"blocks.{i}"] for i in model.target_layers]
            seq_len = efs[0].shape[1]
            dim = efs[0].shape[2]
            prefix_len = 1 + model.encoder.num_register_tokens
            patch_len = seq_len - prefix_len
            side = int(round(patch_len ** 0.5))
        del bench_imgs
        gc.collect()

        ram_prefix = torch.empty((n_imgs, prefix_len, dim), dtype=torch.bfloat16)
        ram_en = torch.empty((n_imgs, 2, patch_len, dim), dtype=torch.bfloat16)
        cache_bs = 8 if dataset_name == "visa" else 16
        with torch.no_grad():
            for s in range(0, n_imgs, 64):
                e = min(n_imgs, s + 64)
                chunk_imgs = preload_images(build_paths[s:e], transform)
                for cs in range(0, len(chunk_imgs), cache_bs):
                    ce = min(len(chunk_imgs), cs + cache_bs)
                    bx = chunk_imgs[cs:ce].to(device=device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        raw_f = model.encoder(bx)
                        efs = [raw_f[f"blocks.{i}"] for i in model.target_layers]
                        x_fused = model._fuse_feature(efs)
                        en_list = [model._fuse_feature([efs[idx] for idx in idxs]) for idxs in model.fuse_layer_encoder]
                        en_list = [t[:, prefix_len:, :] for t in en_list]
                    ram_prefix[s + cs : s + ce] = x_fused[:, :prefix_len, :].bfloat16().cpu()
                    ram_en[s + cs : s + ce, 0] = en_list[0].bfloat16().cpu()
                    ram_en[s + cs : s + ce, 1] = en_list[1].bfloat16().cpu()
                del chunk_imgs
        model.encoder.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        model.train()
        rng = np.random.default_rng(0)
        for step in range(total_steps):
            opt.zero_grad()
            loss_val = 0.0
            for _ in range(grad_accum):
                idx = torch.as_tensor(rng.integers(0, n_imgs, size=micro_bs), dtype=torch.long)
                pref_b = ram_prefix[idx].to(device=device, non_blocking=True)
                en_b = ram_en[idx].to(device=device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    x_b = torch.cat([pref_b, 0.5 * (en_b[:, 0] + en_b[:, 1])], dim=1)
                    for blk in model.bottleneck:
                        x_b = blk(x_b)
                    de_list = []
                    for blk in model.decoder:
                        x_b = blk(x_b, attn_mask=None)
                        de_list.append(x_b)
                    de_list = de_list[::-1]
                    de = [model._fuse_feature([de_list[j] for j in idxs]) for idxs in model.fuse_layer_decoder]
                    de_sp = model._process_features_for_spatial_output(de, side, side)
                    en_sp = [
                        en_b[:, 0].permute(0, 2, 1).reshape(micro_bs, dim, side, side).contiguous(),
                        en_b[:, 1].permute(0, 2, 1).reshape(micro_bs, dim, side, side).contiguous(),
                    ]
                loss = model.loss_fn(
                    encoder_features=[t.float() for t in en_sp],
                    decoder_features=[t.float() for t in de_sp],
                    global_step=step,
                ) / grad_accum
                loss.backward()
                loss_val += float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 0.1)
            opt.step()
            sched.step()
            if (step + 1) % 250 == 0 or step == total_steps - 1:
                print(f"  [{dataset_name}] {model_tag} step {step + 1}/{total_steps} loss={loss_val:.4f}", flush=True)

        del ram_prefix, ram_en
        gc.collect()
        model.encoder.to(device)
        save_trainable_ckpt(ckpt_path, trainable)
        save_json(CKPT_DIR / f"{dataset_name}__{model_tag}.meta.json", {"build_seconds": build_seconds, "build_vram_peak_bytes": build_vram})

    art_fp32 = state_dict_bytes(trainable, half=False)
    art_fp16 = state_dict_bytes(trainable, half=True)

    eval_bs = 8 if dataset_name == "visa" else 16
    rows = []
    for cat in cats:
        dest = OUT_DIR / dataset_name / model_tag / f"{cat}.json"
        if dest.exists():
            rows.append(json.loads(dest.read_text(encoding="utf-8")))
            continue
        split = splits_by_cat[cat]
        evaluator = ExtendedLocalization(split["masks"]).on_device(device)
        scores, maps = eval_end_to_end(model, split["splits"]["test"]["paths"], transform, device, batch_size=eval_bs)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": model_tag,
            "category": cat,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "artifact_bytes": art_fp32,
            "artifact_fp16_bytes": art_fp16,
            "backbone_bytes": bb_bytes,
            "build_seconds": build_seconds,
            "build_vram_peak_bytes": build_vram,
            "scope": "unified_multiclass" if dataset_name in ("mvtec_ad", "visa", "btad") else "single_class",
            **metrics,
        }
        save_json(dest, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {model_tag:22s} | {cat:10s} | I-AUROC={100*row['image_auroc']:.2f}% "
            f"| SmallPRO@5={100*row['small_aupro_05']:.2f}% | PRO@30={100*row['aupro_30']:.2f}%",
            flush=True,
        )
        del evaluator, scores, maps
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def train_and_eval_inp_former(
    model_tag: str,
    encoder_name: str,
    dataset_name: str,
    splits_by_cat: dict[str, dict],
    total_steps: int,
    device: torch.device,
) -> list[dict]:
    cats = list(splits_by_cat.keys())
    pending = [c for c in cats if not (OUT_DIR / dataset_name / model_tag / f"{c}.json").exists()]
    ckpt_path = CKPT_DIR / f"{dataset_name}__{model_tag}.pt"
    if not pending and ckpt_path.exists():
        return [json.loads((OUT_DIR / dataset_name / model_tag / f"{c}.json").read_text(encoding="utf-8")) for c in cats]

    is_mvtec = dataset_name == "mvtec_ad"
    transform = make_transform((448, 448) if is_mvtec else (392, 392), (392, 392) if is_mvtec else None)

    torch.manual_seed(0)
    model = InpFormerModel(encoder_name=encoder_name, inp_num=6, remove_class_token=True).to(device)
    for p in model.parameters():
        p.requires_grad = False
    trainable = torch.nn.ModuleList([model.bottleneck, model.decoder, model.aggregation, model.prototype_token])
    for p in trainable.parameters():
        p.requires_grad = True
    model.encoder.eval()
    init_transformer_trainable(trainable)
    bb_bytes = sum(p.numel() * 2 for p in model.encoder.parameters())

    if ckpt_path.exists() and len(pending) < len(cats):
        trainable.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        meta = json.loads((CKPT_DIR / f"{dataset_name}__{model_tag}.meta.json").read_text(encoding="utf-8"))
        build_seconds = meta["build_seconds"]
        build_vram = meta["build_vram_peak_bytes"]
    else:
        build_paths = select_unified_build_paths(splits_by_cat, cats)
        n_imgs = len(build_paths)
        micro_bs = 4 if "vit_base" in encoder_name else 8
        grad_accum = 16 // micro_bs
        print(f"[{dataset_name}] {model_tag}: benchmarking {n_imgs} build images (micro_bs={micro_bs}, accum={grad_accum})...", flush=True)
        bench_imgs = preload_images(build_paths[: min(128, n_imgs)], transform)

        opt = StableAdamW(
            [{"params": trainable.parameters()}],
            lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10,
        )
        sched = WarmCosineScheduler(opt, base_value=1e-3, final_value=1e-4, total_iters=total_steps, warmup_iters=100)

        model.train()
        model.encoder.eval()
        rng = np.random.default_rng(0)
        for _ in range(2):
            opt.zero_grad()
            for _ in range(grad_accum):
                idx = rng.integers(0, len(bench_imgs), size=micro_bs)
                bx = bench_imgs[idx].to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    en, de, inp_l = model.get_encoder_decoder_inploss(bx.type(model.prototype_token[0].dtype))
                loss = model.loss([t.float() for t in en], [t.float() for t in de], inp_l.float()) / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 0.1)
            opt.step()
            sched.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_bench0 = perf_counter()
        for _ in range(5):
            opt.zero_grad()
            for _ in range(grad_accum):
                idx = rng.integers(0, len(bench_imgs), size=micro_bs)
                bx = bench_imgs[idx].to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    en, de, inp_l = model.get_encoder_decoder_inploss(bx.type(model.prototype_token[0].dtype))
                loss = model.loss([t.float() for t in en], [t.float() for t in de], inp_l.float()) / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 0.1)
            opt.step()
            sched.step()
        torch.cuda.synchronize(device)
        sec_per_step = (perf_counter() - t_bench0) / 5.0
        build_vram = int(torch.cuda.max_memory_allocated(device))
        build_seconds = float(sec_per_step * total_steps)
        print(f"[{dataset_name}] {model_tag}: end-to-end {sec_per_step:.3f}s/step -> est {build_seconds/60:.2f} min, VRAM={build_vram/1048576:.1f} MiB", flush=True)

        torch.manual_seed(0)
        init_transformer_trainable(trainable)
        opt = StableAdamW(
            [{"params": trainable.parameters()}],
            lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10,
        )
        sched = WarmCosineScheduler(opt, base_value=1e-3, final_value=1e-4, total_iters=total_steps, warmup_iters=100)

        with torch.no_grad():
            feats = model.encoder(bench_imgs[:1].to(device=device, dtype=torch.float32))
            efs = [feats[f"blocks.{i}"] for i in model.target_layers]
            patch_len = efs[0].shape[1] - 1 - model.encoder.num_register_tokens
            dim = efs[0].shape[2]
            side = int(round(patch_len ** 0.5))
        del bench_imgs
        gc.collect()

        ram_en = torch.empty((n_imgs, 2, patch_len, dim), dtype=torch.bfloat16)
        cache_bs = 8 if dataset_name == "visa" else 16
        with torch.no_grad():
            for s in range(0, n_imgs, 64):
                e = min(n_imgs, s + 64)
                chunk_imgs = preload_images(build_paths[s:e], transform)
                for cs in range(0, len(chunk_imgs), cache_bs):
                    ce = min(len(chunk_imgs), cs + cache_bs)
                    bx = chunk_imgs[cs:ce].to(device=device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        raw_f = model.encoder(bx)
                        efs = [raw_f[f"blocks.{i}"][:, 1 + model.encoder.num_register_tokens :, :] for i in model.target_layers]
                        en0 = model._fuse_feature([efs[idx] for idx in model.fuse_layer_encoder[0]])
                        en1 = model._fuse_feature([efs[idx] for idx in model.fuse_layer_encoder[1]])
                    ram_en[s + cs : s + ce, 0] = en0.bfloat16().cpu()
                    ram_en[s + cs : s + ce, 1] = en1.bfloat16().cpu()
                del chunk_imgs
        model.encoder.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        model.train()
        rng = np.random.default_rng(0)
        for step in range(total_steps):
            opt.zero_grad()
            loss_val = 0.0
            for _ in range(grad_accum):
                idx = torch.as_tensor(rng.integers(0, n_imgs, size=micro_bs), dtype=torch.long)
                en_b = ram_en[idx].to(device=device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    x_b = 0.5 * (en_b[:, 0] + en_b[:, 1])
                    agg_proto = model.prototype_token[0]
                    for blk in model.aggregation:
                        agg_proto = blk(agg_proto.unsqueeze(0).repeat((micro_bs, 1, 1)), x_b)
                    inp_loss = model.get_inp_loss(x_b, agg_proto)
                    x_hid = x_b
                    for blk in model.bottleneck:
                        x_hid = blk(x_hid)
                    de_list = []
                    for blk in model.decoder:
                        x_hid = blk(x_hid, agg_proto)
                        de_list.append(x_hid)
                    de_list = de_list[::-1]
                    de = [model._fuse_feature([de_list[j] for j in idxs]) for idxs in model.fuse_layer_decoder]
                    de_sp = [d.permute(0, 2, 1).reshape(micro_bs, dim, side, side).contiguous() for d in de]
                    en_sp = [
                        en_b[:, 0].permute(0, 2, 1).reshape(micro_bs, dim, side, side).contiguous(),
                        en_b[:, 1].permute(0, 2, 1).reshape(micro_bs, dim, side, side).contiguous(),
                    ]
                loss = model.loss(
                    encoder_features=[t.float() for t in en_sp],
                    decoder_features=[t.float() for t in de_sp],
                    inp_loss=inp_loss.float(),
                ) / grad_accum
                loss.backward()
                loss_val += float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 0.1)
            opt.step()
            sched.step()
            if (step + 1) % 250 == 0 or step == total_steps - 1:
                print(f"  [{dataset_name}] {model_tag} step {step + 1}/{total_steps} loss={loss_val:.4f}", flush=True)

        del ram_en
        gc.collect()
        model.encoder.to(device)
        save_trainable_ckpt(ckpt_path, trainable)
        save_json(CKPT_DIR / f"{dataset_name}__{model_tag}.meta.json", {"build_seconds": build_seconds, "build_vram_peak_bytes": build_vram})

    art_fp32 = state_dict_bytes(trainable, half=False)
    art_fp16 = state_dict_bytes(trainable, half=True)

    eval_bs = 8 if dataset_name == "visa" else 16
    rows = []
    for cat in cats:
        dest = OUT_DIR / dataset_name / model_tag / f"{cat}.json"
        if dest.exists():
            rows.append(json.loads(dest.read_text(encoding="utf-8")))
            continue
        split = splits_by_cat[cat]
        evaluator = ExtendedLocalization(split["masks"]).on_device(device)
        scores, maps = eval_end_to_end(model, split["splits"]["test"]["paths"], transform, device, batch_size=eval_bs)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": model_tag,
            "category": cat,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "artifact_bytes": art_fp32,
            "artifact_fp16_bytes": art_fp16,
            "backbone_bytes": bb_bytes,
            "build_seconds": build_seconds,
            "build_vram_peak_bytes": build_vram,
            "scope": "unified_multiclass" if dataset_name in ("mvtec_ad", "visa", "btad") else "single_class",
            **metrics,
        }
        save_json(dest, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {model_tag:22s} | {cat:10s} | I-AUROC={100*row['image_auroc']:.2f}% "
            f"| SmallPRO@5={100*row['small_aupro_05']:.2f}% | PRO@30={100*row['aupro_30']:.2f}%",
            flush=True,
        )
        del evaluator, scores, maps
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# SuperSimpleNet (WRN50-2) — Shared frozen extractor + GPU Perlin pool
# ---------------------------------------------------------------------------

def run_supersimplenet_suite(dataset_name: str, splits_by_cat: dict[str, dict], device: torch.device) -> list[dict]:
    model_tag = "supersimplenet-wrn50"
    cats = list(splits_by_cat.keys())
    pending = [c for c in cats if not (OUT_DIR / dataset_name / model_tag / f"{c}.json").exists()]
    if not pending:
        return [json.loads((OUT_DIR / dataset_name / model_tag / f"{c}.json").read_text(encoding="utf-8")) for c in cats]

    transform = make_transform((256, 256), None)
    loss_fn = SSNLoss()
    base_model = SupersimplenetModel(
        perlin_threshold=0.2, backbone="wide_resnet50_2.tv_in1k", layers=["layer2", "layer3"],
        stop_grad=True, adapt_cls_features=False,
    ).to(device)
    base_model.feature_extractor.eval()
    bb_bytes = sum(p.numel() * 2 for p in base_model.feature_extractor.parameters())

    # Pre-generate i.i.d. Perlin mask pool ONCE on CPU (~3s) then move to GPU (2,048 masks @ 64x64)
    print(f"[{dataset_name}] {model_tag}: generating 2048 Perlin masks once on CPU...", flush=True)
    from anomalib.data.utils.generators.perlin import generate_perlin_noise
    cpu_dev = torch.device("cpu")
    p_list = []
    for i in range(2048):
        if i % 2 == 0:
            pn = generate_perlin_noise(64, 64, device=cpu_dev)
            if not (pn > 0.2).any():
                pn = ((pn - pn.min()) / (pn.max() - pn.min() + 1e-8)) * 2.0 - 1.0
            m = (pn > 0.2).reshape(1, 64, 64).to(torch.bfloat16)
        else:
            m = torch.zeros((1, 64, 64), dtype=torch.bfloat16)
        p_list.append(m)
    perlin_pool = torch.stack(p_list, dim=0).to(device)

    ch = base_model.adaptor.projection.in_channels
    rows = []
    epochs = 80
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for cat in cats:
        dest = OUT_DIR / dataset_name / model_tag / f"{cat}.json"
        if dest.exists():
            rows.append(json.loads(dest.read_text(encoding="utf-8")))
            continue
        split = splits_by_cat[cat]
        train_imgs = preload_images(split["splits"]["build"]["paths"], transform)
        n_imgs = len(train_imgs)
        eff_bs = min(16, n_imgs)
        micro_bs = min(8, eff_bs)
        steps_per_epoch = max(1, (n_imgs + eff_bs - 1) // eff_bs)
        epochs_cat = min(epochs, max(1, 1000 // steps_per_epoch))
        m1 = max(1, int(epochs_cat * 0.8))
        m2 = max(m1 + 1, int(epochs_cat * 0.9))

        # Fresh adaptor & segdec per category, sharing frozen feature_extractor
        torch.manual_seed(0)
        from anomalib.models.image.supersimplenet.torch_model import FeatureAdapter, SegmentationDetectionModule
        base_model.feature_extractor.to(device)
        base_model.adaptor = FeatureAdapter(ch).to(device)
        base_model.segdec = SegmentationDetectionModule(channel_dim=ch, stop_grad=True).to(device)
        trainable = torch.nn.ModuleList([base_model.adaptor, base_model.segdec])

        opt = torch.optim.AdamW([
            {"params": base_model.adaptor.parameters(), "lr": 0.0001},
            {"params": base_model.segdec.parameters(), "lr": 0.0002, "weight_decay": 0.00001},
        ])
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[m1, m2], gamma=0.4)

        l2_list, l3_list = [], []
        with torch.no_grad():
            for s in range(0, n_imgs, 32):
                raw_d = base_model.feature_extractor.feature_extractor(
                    train_imgs[s : s + 32].to(device=device, dtype=torch.float32)
                )
                vals = list(raw_d.values())
                l2_list.append(vals[0].bfloat16().cpu())
                l3_list.append(vals[1].bfloat16().cpu())
        del train_imgs
        base_model.feature_extractor.cpu()
        torch.cuda.empty_cache()
        store_l2 = torch.cat(l2_list, dim=0).pin_memory()
        store_l3 = torch.cat(l3_list, dim=0).pin_memory()
        del l2_list, l3_list

        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        t0 = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        base_model.train()
        base_model.feature_extractor.eval()
        rng = np.random.default_rng(0)
        for _ in range(epochs_cat):
            perm = rng.permutation(n_imgs)
            for s in range(0, n_imgs, eff_bs):
                full_idx = perm[s : s + eff_bs]
                chunks = [full_idx[c : c + micro_bs] for c in range(0, len(full_idx), micro_bs)]
                n_chunks = len(chunks)
                opt.zero_grad()
                for c_idx in chunks:
                    idx_cpu = torch.as_tensor(c_idx, dtype=torch.long)
                    b2 = store_l2.index_select(0, idx_cpu).to(device, non_blocking=True)
                    b3 = store_l3.index_select(0, idx_cpu).to(device, non_blocking=True)
                    b = len(idx_cpu)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        with torch.no_grad():
                            u2 = F.interpolate(b2, size=(64, 64), mode="bilinear")
                            u3 = F.interpolate(b3, size=(64, 64), mode="bilinear")
                            feats = F.avg_pool2d(torch.cat((u2, u3), dim=1), kernel_size=3, stride=1, padding=1)
                        adapted = base_model.adaptor(feats)
                        f_dup = torch.cat((feats, feats), dim=0)
                        a_dup = torch.cat((adapted, adapted), dim=0)
                        p_idx = torch.randint(0, 2048, (b * 2,), device=device)
                        noise_mask = perlin_pool[p_idx]
                        noise = torch.randn_like(a_dup) * 0.015
                        p_adapt = a_dup + noise * noise_mask
                        p_feat = f_dup + noise * noise_mask
                        mk = (noise_mask > 0).float()
                        lb = (noise_mask.reshape(b * 2, -1).any(dim=1)).float()
                        amap, ascore = base_model.segdec(seg_features=p_adapt, cls_features=p_feat)
                        loss = loss_fn(pred_map=amap.float(), pred_score=ascore.float(), target_mask=mk, target_label=lb) / n_chunks
                    loss.backward()
                opt.step()
            sched.step()
        torch.cuda.synchronize(device)
        build_seconds = perf_counter() - t0
        build_vram = int(torch.cuda.max_memory_allocated(device))
        del store_l2, store_l3
        torch.cuda.empty_cache()
        base_model.feature_extractor.to(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        ckpt_path = CKPT_DIR / f"{dataset_name}__{model_tag}__{cat}.pt"
        save_trainable_ckpt(ckpt_path, trainable)
        art_fp32 = state_dict_bytes(trainable, half=False)
        art_fp16 = state_dict_bytes(trainable, half=True)

        evaluator = ExtendedLocalization(split["masks"]).on_device(device)
        scores, maps = eval_end_to_end(base_model, split["splits"]["test"]["paths"], transform, device, batch_size=16)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": model_tag,
            "category": cat,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "artifact_bytes": art_fp32,
            "artifact_fp16_bytes": art_fp16,
            "backbone_bytes": bb_bytes,
            "build_seconds": build_seconds,
            "build_vram_peak_bytes": build_vram,
            "scope": "per_category",
            **metrics,
        }
        save_json(dest, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {model_tag:22s} | {cat:10s} | t={build_seconds:.1f}s | I-AUROC={100*row['image_auroc']:.2f}% "
            f"| SmallPRO@5={100*row['small_aupro_05']:.2f}% | PRO@30={100*row['aupro_30']:.2f}% | MiB={art_fp32/1048576:.1f}",
            flush=True,
        )
        del evaluator, scores, maps
        torch.cuda.empty_cache()

    del base_model, perlin_pool
    gc.collect()
    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# RD4AD (WRN50-2) — Shared frozen encoder + GPU bfloat16 features
# ---------------------------------------------------------------------------

def run_rd4ad_suite(dataset_name: str, splits_by_cat: dict[str, dict], device: torch.device, *, model_tag: str = "rd4ad-wrn50", epochs: int = 60, cap_visa_steps: bool = True) -> list[dict]:
    cats = list(splits_by_cat.keys())
    pending = [c for c in cats if not (OUT_DIR / dataset_name / model_tag / f"{c}.json").exists()]
    if not pending:
        return [json.loads((OUT_DIR / dataset_name / model_tag / f"{c}.json").read_text(encoding="utf-8")) for c in cats]

    from anomalib.models.components.backbone import get_decoder
    transform = make_transform((256, 256), None)
    loss_fn = ReverseDistillationLoss()
    base_model = ReverseDistillationModel(
        backbone="wide_resnet50_2", input_size=(256, 256), layers=("layer1", "layer2", "layer3"),
        anomaly_map_mode=AnomalyMapGenerationMode.MULTIPLY, pre_trained=True,
    ).to(device)
    base_model.encoder.eval()
    bb_bytes = sum(p.numel() * 2 for p in base_model.encoder.parameters())

    rows = []
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for cat in cats:
        dest = OUT_DIR / dataset_name / model_tag / f"{cat}.json"
        if dest.exists():
            rows.append(json.loads(dest.read_text(encoding="utf-8")))
            continue
        split = splits_by_cat[cat]
        train_imgs = preload_images(split["splits"]["build"]["paths"], transform)
        n_imgs = len(train_imgs)
        batch_size = min(16 if not cap_visa_steps else 32, n_imgs)
        steps_per_epoch = max(1, (n_imgs + batch_size - 1) // batch_size)
        if not cap_visa_steps:
            epochs_cat = min(epochs, max(1, 1200 // steps_per_epoch))
        elif dataset_name == "visa":
            epochs_cat = min(epochs, max(1, 400 // steps_per_epoch))
        else:
            epochs_cat = epochs

        torch.manual_seed(0)
        base_model.encoder.to(device)
        base_model.bottleneck = get_bottleneck_layer("wide_resnet50_2").to(device)
        base_model.decoder = get_decoder("wide_resnet50_2").to(device)
        trainable = torch.nn.ModuleList([base_model.bottleneck, base_model.decoder])
        opt = torch.optim.Adam(trainable.parameters(), lr=0.005, betas=(0.5, 0.99), fused=True)

        f1, f2, f3 = [], [], []
        enc_bs = 16 if dataset_name == "visa" else 32
        with torch.no_grad():
            for s in range(0, n_imgs, enc_bs):
                ef = list(base_model.encoder(train_imgs[s : s + enc_bs].to(device=device, dtype=torch.float32)).values())
                f1.append(ef[0].bfloat16().cpu())
                f2.append(ef[1].bfloat16().cpu())
                f3.append(ef[2].bfloat16().cpu())
        cpu_f1, cpu_f2, cpu_f3 = torch.cat(f1), torch.cat(f2), torch.cat(f3)
        del train_imgs, f1, f2, f3
        base_model.encoder.cpu()
        torch.cuda.empty_cache()

        free_b, _ = torch.cuda.mem_get_info(device)
        need_b = cpu_f1.nbytes + cpu_f2.nbytes + cpu_f3.nbytes + (3584 * 1024 * 1024)
        on_gpu_f1 = need_b < free_b
        f1_store = cpu_f1.to(device) if on_gpu_f1 else cpu_f1.pin_memory()
        gpu_f2 = cpu_f2.to(device)
        gpu_f3 = cpu_f3.to(device)
        del cpu_f1, cpu_f2, cpu_f3

        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        t0 = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        base_model.train()
        base_model.encoder.eval()
        rng = np.random.default_rng(0)
        for _ in range(epochs_cat):
            perm = rng.permutation(n_imgs)
            for s in range(0, n_imgs, batch_size):
                idx_cpu = torch.as_tensor(perm[s : s + batch_size], dtype=torch.long)
                idx_gpu = idx_cpu.to(device, non_blocking=True)
                b1 = f1_store.index_select(0, idx_gpu) if on_gpu_f1 else f1_store.index_select(0, idx_cpu).to(device, non_blocking=True)
                ef_b = [b1, gpu_f2.index_select(0, idx_gpu), gpu_f3.index_select(0, idx_gpu)]
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    de_b = base_model.decoder(base_model.bottleneck(ef_b))
                    loss = loss_fn([t.float() for t in ef_b], [t.float() for t in de_b])
                loss.backward()
                opt.step()
        torch.cuda.synchronize(device)
        build_seconds = perf_counter() - t0
        build_vram = int(torch.cuda.max_memory_allocated(device))
        del f1_store, gpu_f2, gpu_f3
        torch.cuda.empty_cache()
        base_model.encoder.to(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        ckpt_path = CKPT_DIR / f"{dataset_name}__{model_tag}__{cat}.pt"
        save_trainable_ckpt(ckpt_path, trainable)
        art_fp32 = state_dict_bytes(trainable, half=False)
        art_fp16 = state_dict_bytes(trainable, half=True)

        evaluator = ExtendedLocalization(split["masks"]).on_device(device)
        scores, maps = eval_end_to_end(base_model, split["splits"]["test"]["paths"], transform, device, batch_size=8 if dataset_name == "visa" else 16)
        metrics = evaluate_predictions(split["labels"], split["masks"], scores, maps, device, evaluator)
        row = {
            "dataset": dataset_name,
            "model": model_tag,
            "category": cat,
            "seed": 0,
            "manifest_sha256": split["manifest_sha256"],
            "test_images": len(split["labels"]),
            "artifact_bytes": art_fp32,
            "artifact_fp16_bytes": art_fp16,
            "backbone_bytes": bb_bytes,
            "build_seconds": build_seconds,
            "build_vram_peak_bytes": build_vram,
            "scope": "per_category",
            **metrics,
        }
        save_json(dest, row)
        rows.append(row)
        print(
            f"[{dataset_name}] {model_tag:22s} | {cat:10s} | t={build_seconds:.1f}s | I-AUROC={100*row['image_auroc']:.2f}% "
            f"| SmallPRO@5={100*row['small_aupro_05']:.2f}% | PRO@30={100*row['aupro_30']:.2f}% | MiB={art_fp32/1048576:.1f}",
            flush=True,
        )
        del evaluator, scores, maps
        torch.cuda.empty_cache()

    del base_model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("mvtec_ad", "kolektor_sdd2", "visa", "btad"), default=["mvtec_ad", "kolektor_sdd2"])
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=[
        "dinomaly-s14-reg4", "dinomaly-b14-reg4", "inp-former-b14-reg4", "supersimplenet-wrn50", "rd4ad-wrn50"
    ])
    args = parser.parse_args()
    device = start_device()

    for ds in args.datasets:
        if args.categories:
            cats = args.categories
        elif ds == "mvtec_ad":
            cats = list(CATEGORIES)
        elif ds == "visa":
            cats = list(VISA_CATEGORIES)
        elif ds == "btad":
            cats = list(BTAD_CATEGORIES)
        else:
            cats = ["kolektor"]
        splits_by_cat = {
            c: (
                load_mvtec_split(c) if ds == "mvtec_ad"
                else (load_visa_split(c) if ds == "visa"
                      else (load_btad_split(c) if ds == "btad" else load_kolektor_split()))
            )
            for c in cats
        }
        vit_steps = 3500 if ds in ("mvtec_ad", "visa") else (2000 if ds == "btad" else 1200)

        if "dinomaly-s14-reg4" in args.models:
            train_and_eval_dinomaly("dinomaly-s14-reg4", "vit_small_patch14_reg4_dinov2", ds, splits_by_cat, vit_steps, device)
        if "dinomaly-b14-reg4" in args.models:
            train_and_eval_dinomaly("dinomaly-b14-reg4", "vit_base_patch14_reg4_dinov2", ds, splits_by_cat, vit_steps, device)
        if "inp-former-b14-reg4" in args.models:
            train_and_eval_inp_former("inp-former-b14-reg4", "vit_base_patch14_reg4_dinov2", ds, splits_by_cat, vit_steps, device)
        if "supersimplenet-wrn50" in args.models:
            run_supersimplenet_suite(ds, splits_by_cat, device)
        if "rd4ad-wrn50" in args.models:
            run_rd4ad_suite(ds, splits_by_cat, device)
        if "rd4ad-wrn50-200ep" in args.models:
            run_rd4ad_suite(ds, splits_by_cat, device, model_tag="rd4ad-wrn50-200ep", epochs=200, cap_visa_steps=False)


if __name__ == "__main__":
    main()
