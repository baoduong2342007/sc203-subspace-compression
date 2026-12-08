"""Stage 8B — Cross-Family Backbone Generalization & DINOv2 Block-Group Ablation (Strictly Additive).

Closes two top-tier Reviewer #2 questions without modifying any locked Stage 4 core file
or existing Stage 8 Session 0..4 runner/checkpoints:

  --mode cross_family  : Dev-27 (MVTec-15 + VisA-12) evaluation on TWO non-DINOv2 families:
                         1) CNN: torchvision WideResNet-50-2 (IMAGENET1K_V1, PatchCore-inspired
                            layer2 + upsampled layer3, 3x3 stride-1 avgpool, D=1536, 28x28 at 224px).
                         2) Vision-Language ViT: timm CLIP ViT-B/16 (vit_base_patch16_clip_224.openai,
                            blocks 5..8 with visual token norm, D=768, 14x14 at native 224px, exact
                            OpenAI CLIP RGB normalization).
                         Explicitly separates FORCED-MINOR mechanism (minor_raw_rtn, minor_C1,
                         minor_S2, minor_fp32_same_rank @64 KiB) from ADAPTIVE-POLICY deployment
                         (adaptive_C1_64k, adaptive_S2_64k, Bplus_full) and matched-byte Top controls
                         (top_left_dct_s1, top_left_dct_s2 @64 KiB, top_fp16_full).

  --mode dino_blocks   : Dev-27 DINOv2-B/14 (392+784) single-pass block-group ablation across
                         equal 4-block groups: early=(1,2,3,4), mid=(5,6,7,8) [locked SC203],
                         late=(8,9,10,11) [shared block 8 for controlled 4-block aggregation].
                         Includes a mandatory sentinel parity gate on `mid` vs locked `features.py`
                         before running Dev-27.

All outputs write strictly under:
  <drive_out>/10_stage8_paper_closure/session2_cross_family_and_blocks/
with atomic per-category checkpoints under:
  <drive_out>/10_stage8_paper_closure/checkpoints/session2_cross_family/
"""

from __future__ import annotations

import argparse
import csv
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms.v2 import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage

from ..checkpointing import AtomicDriveCheckpoint
from ..datasets_extra import DATASET_SOURCES, load_locked_manifest_split
from ..metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from ..stage8_mechanisms import (
    compute_dead_zone_stats,
    compute_post_qr_leakage_and_bound,
    compute_second_moment_about_mu_f64,
    encode_stage8_subspace_bank,
    stratified_class_level_inference,
)
from ..subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    dct2_matrix,
    deserialize_class_bank,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)
from .stage7_v3_optim import (
    S2_GAMMA,
    _reconstruct_pre_qr_basis_from_sc3b,
    compute_build_cov_f64,
    get_runtime_fingerprint,
    resolve_unique_artifact,
    verify_stage4_core_hashes,
)

CROSS_FAMILY_PROTOCOL_VERSION = "sc203-stage8b-cross-family-blocks-2026-12"
STAGE8_OUT_SUBDIR = "10_stage8_paper_closure"
CROSS_FAMILY_SUBDIR = "session2_cross_family_and_blocks"
STAGE8B_ROOT_SEED = 20388

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_MODEL_NAME = "vit_base_patch16_clip_224.openai"

DEV_MVTEC_CATS = list(DATASET_SOURCES["mvtec_ad"]["categories"])
DEV_VISA_CATS = list(DATASET_SOURCES["visa"]["categories"])
DEV_PAIRS: list[tuple[str, str]] = [("mvtec_ad", c) for c in DEV_MVTEC_CATS] + [("visa", c) for c in DEV_VISA_CATS]

DINO_BLOCK_GROUPS: dict[str, tuple[int, int, int, int]] = {
    "early_1_4": (1, 2, 3, 4),
    "mid_5_8": (5, 6, 7, 8),
    "late_8_11": (8, 9, 10, 11),
}


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def _write_json(path: Path, doc: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return sha256(raw).hexdigest()


def _resolve_lock_manifest(drive_out: Path) -> Path:
    env_p = os.environ.get("SC203_STAGE4_LOCK_MANIFEST")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    return resolve_unique_artifact(
        drive_out,
        "stage4_lock_manifest.json",
        ("stage4_lock_manifest.json", "03_results/stage4_blind_eval/stage4_lock_manifest.json"),
    )


def build_normalized_transform(
    side: int,
    preprocessing: str,
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
):
    """Exact geometry matching locked SC203 protocol with backbone-specific RGB normalization."""
    if preprocessing == "center-crop":
        resize_side = round(side * 8 / 7)
        ops = [
            ToImage(),
            Resize((resize_side, resize_side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            CenterCrop((side, side)),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=mean, std=std),
        ]
    elif preprocessing == "full-frame":
        ops = [
            ToImage(),
            Resize((side, side), interpolation=InterpolationMode.BICUBIC, antialias=True),
            ToDtype(torch.float32, scale=True),
            Normalize(mean=mean, std=std),
        ]
    else:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    return Compose(ops)


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving key names."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


# ---------------------------------------------------------------------------
# Cross-Family Spectral & Codec Diagnostics (Dimension-Aware)
# ---------------------------------------------------------------------------


def compute_basis_geometry_diagnostics(
    spectrum: PCASpectrum,
    u_source: torch.Tensor,
    *,
    u_pre_qr: torch.Tensor | None = None,
    q_mat: torch.Tensor | None = None,
    m_build: torch.Tensor | None = None,
    m_test_normal: torch.Tensor | None = None,
    side: str = "minor",
    device: torch.device = torch.device("cpu"),
    levels: int = 7,
) -> dict[str, Any]:
    """Compute dimension-aware spectral spikiness, dead-zone, rank deficiency, and post-QR leakage."""
    dim = int(spectrum.dim)
    m_cols = int(u_source.shape[1])
    evals = spectrum.evals.to(dtype=torch.float64).cpu()
    k_top = int(spectrum.k_top)
    eigengap_boundary = (
        float(evals[k_top - 1].item() - evals[k_top].item())
        if (0 < k_top < dim)
        else 0.0
    )
    near_zero_eval_frac = float((evals <= 1e-10 * max(float(evals[0].item()), 1e-12)).to(torch.float64).mean().item())

    u_raw = u_source.to(device=torch.device("cpu"), dtype=torch.float64)
    u_dct = dct2_matrix(dim, dtype=torch.float64) @ u_raw if m_cols > 0 else u_raw

    def _spikiness_and_zero_code(mat: torch.Tensor) -> dict[str, float]:
        if mat.shape[1] == 0:
            return {
                "peak_to_l2_max": 0.0,
                "norm_peak_median": 0.0,
                "norm_peak_p95": 0.0,
                "zero_code_frac": 0.0,
                "all_zero_cols": 0,
            }
        l2 = torch.sqrt(mat.square().sum(dim=0).clamp_min(1e-18))
        linf = mat.abs().amax(dim=0)
        p2l2 = (linf / l2).numpy()
        norm_p = p2l2 * math.sqrt(float(dim))  # sqrt(D) * ||u_j||_inf / ||u_j||_2
        # Deployed pre-feedback RTN zero-code fraction using FP16 scale
        sc_fp16 = (linf.float() / float(levels)).clamp_min(1e-7).to(torch.float16).float().to(torch.float64)
        q_codes = torch.round(mat / sc_fp16[None, :]).clamp(-float(levels), float(levels))
        zero_frac = float((q_codes == 0).to(torch.float64).mean().item())
        all_zero_cols = int((q_codes.abs().sum(dim=0) == 0).sum().item())
        return {
            "peak_to_l2_max": float(np.max(p2l2)),
            "norm_peak_median": float(np.median(norm_p)),
            "norm_peak_p95": float(np.percentile(norm_p, 95)),
            "zero_code_frac": zero_frac,
            "all_zero_cols": all_zero_cols,
        }

    dz_raw = compute_dead_zone_stats(u_raw, levels=levels)
    dz_dct = compute_dead_zone_stats(u_dct, levels=levels)
    sp_raw = _spikiness_and_zero_code(u_raw)
    sp_dct = _spikiness_and_zero_code(u_dct)

    out: dict[str, Any] = {
        "dim": dim,
        "k_top": k_top,
        "k_minor": int(spectrum.k_minor),
        "k_top_frac": float(k_top) / float(dim),
        "adaptive_side": str(spectrum.adaptive_side),
        "selected_side": str(side),
        "m_cols": m_cols,
        "n_build_tokens": int(spectrum.n_tokens),
        "eigengap_boundary": eigengap_boundary,
        "near_zero_eval_frac": near_zero_eval_frac,
        "peak_to_l2_max_raw": sp_raw["peak_to_l2_max"],
        "peak_to_l2_max_dct": sp_dct["peak_to_l2_max"],
        "sqrtD_peak_median_raw": sp_raw["norm_peak_median"],
        "sqrtD_peak_p95_raw": sp_raw["norm_peak_p95"],
        "sqrtD_peak_median_dct": sp_dct["norm_peak_median"],
        "sqrtD_peak_p95_dct": sp_dct["norm_peak_p95"],
        "rho_dead_raw_max": dz_raw["rho_dead_exact_max"],
        "rho_dead_raw_mean": dz_raw["rho_dead_exact_mean"],
        "rho_dead_dct_max": dz_dct["rho_dead_exact_max"],
        "rho_dead_dct_mean": dz_dct["rho_dead_exact_mean"],
        "zero_code_frac_raw": sp_raw["zero_code_frac"],
        "zero_code_frac_dct": sp_dct["zero_code_frac"],
        "all_zero_cols_raw": sp_raw["all_zero_cols"],
        "all_zero_cols_dct": sp_dct["all_zero_cols"],
    }

    if u_pre_qr is not None and q_mat is not None and m_build is not None and m_test_normal is not None:
        a_d = u_pre_qr.to(device=device, dtype=torch.float64)
        q_d = q_mat.to(device=device, dtype=torch.float64)
        u_d = u_raw.to(device=device, dtype=torch.float64)
        if m_cols > 0:
            sv = torch.linalg.svdvals(a_d)
            sigma_min = float(sv.min().item())
            num_rank = int((sv > 1e-6 * max(float(sv.max().item()), 1e-12)).sum().item())
            tr_build = float(torch.trace(m_build).item())
            tr_test = float(torch.trace(m_test_normal).item())
            p_u = u_d @ u_d.T
            p_q = q_d @ q_d.T
            if side == "minor":
                e_b_u = float((p_u * m_build).sum().item())
                e_b_q = float((p_q * m_build).sum().item())
                e_t_u = float((p_u * m_test_normal).sum().item())
                e_t_q = float((p_q * m_test_normal).sum().item())
            else:
                e_b_u = tr_build - float((p_u * m_build).sum().item())
                e_b_q = tr_build - float((p_q * m_build).sum().item())
                e_t_u = tr_test - float((p_u * m_test_normal).sum().item())
                e_t_q = tr_test - float((p_q * m_test_normal).sum().item())
            out.update({
                "decoded_sigma_min": sigma_min,
                "decoded_num_rank": num_rank,
                "rank_deficient": int(num_rank < m_cols),
                "post_qr_build_energy_ratio": e_b_q / max(e_b_u, 1e-12),
                "post_qr_test_normal_energy_ratio": e_t_q / max(e_t_u, 1e-12),
                "post_qr_build_delta_over_trC": (e_b_q - e_b_u) / max(tr_build, 1e-12),
                "post_qr_test_delta_over_trC": (e_t_q - e_t_u) / max(tr_test, 1e-12),
                "near_zero_energy_denom": int(e_b_u < 1e-8 * max(tr_build, 1.0)),
            })
            if side == "minor":
                ret_idx = np.arange(dim - m_cols, dim, dtype=np.int64)
                lk = compute_post_qr_leakage_and_bound(spectrum, ret_idx, u_pre_qr, q_mat, m_build, m_test_normal, device)
                out["m3_bound_perp"] = lk["m3_bound_perp"]
                out["m3_bound_holds"] = lk["m3_bound_holds"]
        else:
            out.update({
                "decoded_sigma_min": 1.0,
                "decoded_num_rank": 0,
                "rank_deficient": 0,
                "post_qr_build_energy_ratio": 1.0,
                "post_qr_test_normal_energy_ratio": 1.0,
                "post_qr_build_delta_over_trC": 0.0,
                "post_qr_test_delta_over_trC": 0.0,
                "near_zero_energy_denom": 0,
            })
    return out


# ---------------------------------------------------------------------------
# Cross-Family Feature Extractors (WideResNet-50-2 & CLIP ViT-B/16)
# ---------------------------------------------------------------------------


def aggregate_wrn50_layer2_layer3(feat_l2: torch.Tensor, feat_l3: torch.Tensor) -> torch.Tensor:
    """PatchCore-inspired aggregation: upsample layer3 to layer2 grid, 3x3 stride-1 avgpool, concat -> (B, H*W, 1536)."""
    if feat_l2.ndim != 4 or feat_l3.ndim != 4:
        raise ValueError(f"Expected 4D CNN feature maps, got {feat_l2.shape} and {feat_l3.shape}")
    h2, w2 = int(feat_l2.shape[2]), int(feat_l2.shape[3])
    f2 = F.avg_pool2d(feat_l2.float(), kernel_size=3, stride=1, padding=1, count_include_pad=False)
    f3_up = F.interpolate(feat_l3.float(), size=(h2, w2), mode="bilinear", align_corners=False)
    f3 = F.avg_pool2d(f3_up, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    cat = torch.cat([f2, f3], dim=1)  # (B, 1536, H2, W2)
    return cat.flatten(2).transpose(1, 2).contiguous()  # (B, H2*W2, 1536)


def load_wrn50_extractor(device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

    weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
    model = wide_resnet50_2(weights=weights).eval().requires_grad_(False).half().to(device)
    meta = {
        "backbone": "wide_resnet50_2",
        "family": "cnn",
        "weights": "Wide_ResNet50_2_Weights.IMAGENET1K_V1",
        "input_size": 224,
        "patch_grid": "28x28",
        "dim": 1536,
        "layers": "layer2(512)+upsampled_layer3(1024)_avgpool3x3",
        "norm_mean": list(IMAGENET_MEAN),
        "norm_std": list(IMAGENET_STD),
    }
    return model, meta


@torch.no_grad()
def extract_wrn50_tokens(
    paths: list[Path],
    model: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract (N, 784, 1536) float16 CPU tokens from WideResNet-50-2 at 224x224."""
    tf = build_normalized_transform(224, preprocessing, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    chunks: list[torch.Tensor] = []
    for st in range(0, len(paths), batch_size):
        batch_paths = paths[st : st + batch_size]
        imgs = []
        for p in batch_paths:
            with Image.open(p) as im:
                imgs.append(tf(im.convert("RGB")))
        x = torch.stack(imgs, dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
        # Standard ResNet forward up to layer3
        h = model.conv1(x)
        h = model.bn1(h)
        h = model.relu(h)
        h = model.maxpool(h)
        h = model.layer1(h)
        f2 = model.layer2(h)
        f3 = model.layer3(f2)
        tok = aggregate_wrn50_layer2_layer3(f2, f3)
        if tok.shape[1] != 784 or tok.shape[2] != 1536:
            raise AssertionError(f"Unexpected WRN50 token shape: {tuple(tok.shape)}")
        chunks.append(tok.half().cpu())
    return torch.cat(chunks, dim=0)


def load_clip_vit_extractor(device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    import timm

    model = timm.create_model(CLIP_MODEL_NAME, pretrained=True)
    model.blocks = model.blocks[:9]  # blocks 0..8 inclusive
    model = model.eval().requires_grad_(False).half().to(device)
    meta = {
        "backbone": CLIP_MODEL_NAME,
        "family": "clip_vit",
        "timm_version": str(timm.__version__),
        "input_size": 224,
        "patch_grid": "14x14",
        "dim": 768,
        "layers": "blocks_5_6_7_8_post_norm_avg",
        "norm_mean": list(CLIP_MEAN),
        "norm_std": list(CLIP_STD),
    }
    return model, meta


@torch.no_grad()
def extract_clip_vit_tokens(
    paths: list[Path],
    model: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract (N, 196, 768) float16 CPU tokens from CLIP ViT-B/16 blocks 5..8 at native 224x224."""
    tf = build_normalized_transform(224, preprocessing, mean=CLIP_MEAN, std=CLIP_STD)
    chunks: list[torch.Tensor] = []
    for st in range(0, len(paths), batch_size):
        batch_paths = paths[st : st + batch_size]
        imgs = []
        for p in batch_paths:
            with Image.open(p) as im:
                imgs.append(tf(im.convert("RGB")))
        x = torch.stack(imgs, dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
        lvls = model.forward_intermediates(
            x,
            indices=[5, 6, 7, 8],
            norm=True,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )
        tok = sum(t.float() for t in lvls) / float(len(lvls))
        if tok.shape[1] != 196 or tok.shape[2] != 768:
            raise AssertionError(f"Unexpected CLIP token shape: {tuple(tok.shape)}")
        chunks.append(tok.half().cpu())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# DINOv2-B/14 Single-Pass Multi-Group Block Extractor (max_block=11)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_dinov2_block_groups_single_pass(
    paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    preprocessing: str,
    *,
    block_groups: dict[str, tuple[int, ...]] = DINO_BLOCK_GROUPS,
    batch_size_392: int = 8,
    batch_size_784: int = 4,
    memmap_dir: Path | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Extract all block groups at 392 and 784 in ONE forward pass per resolution (through block 11)."""
    all_indices = sorted({b for grp in block_groups.values() for b in grp})
    idx_pos = {b: i for i, b in enumerate(all_indices)}
    group_names = list(block_groups.keys())
    n_total = len(paths)
    if memmap_dir is not None:
        memmap_dir.mkdir(parents=True, exist_ok=True)

    result_by_group: dict[str, list[torch.Tensor]] = {g: [] for g in group_names}

    for side, bsz_cfg in ((392, batch_size_392), (784, batch_size_784)):
        tf = build_normalized_transform(side, preprocessing, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mmaps: dict[str, np.memmap] = {}
        lists: dict[str, list[torch.Tensor]] = {g: [] for g in group_names}
        offset = 0
        for st in range(0, n_total, bsz_cfg):
            chunk = paths[st : st + bsz_cfg]
            bsz = len(chunk)
            imgs = []
            for p in chunk:
                with Image.open(p) as im:
                    imgs.append(tf(im.convert("RGB")))
            x = torch.stack(imgs, dim=0).to(device=device, dtype=torch.float16, non_blocking=True)
            lvls = encoder.forward_intermediates(
                x,
                indices=all_indices,
                norm=False,
                stop_early=True,
                output_fmt="NLC",
                intermediates_only=True,
            )
            lvls_f32 = [t.float() for t in lvls]
            for gname, b_tuple in block_groups.items():
                avg = (sum(lvls_f32[idx_pos[b]] for b in b_tuple) / float(len(b_tuple))).half().cpu()
                if memmap_dir is not None:
                    if gname not in mmaps:
                        mm_p = memmap_dir / f"{gname}_{side}.fp16"
                        mmaps[gname] = np.memmap(mm_p, dtype=np.float16, mode="w+", shape=(n_total, *avg.shape[1:]))
                    mmaps[gname][offset : offset + bsz] = avg.numpy()
                else:
                    lists[gname].append(avg)
            offset += bsz

        for gname in group_names:
            if gname in mmaps:
                mmaps[gname].flush()
                result_by_group[gname].append(torch.from_numpy(mmaps[gname]))
            else:
                result_by_group[gname].append(torch.cat(lists[gname], dim=0))
    return result_by_group


def verify_dino_mid_group_parity_gate(
    paths: list[Path],
    preprocessing: str,
    device: torch.device,
) -> dict[str, Any]:
    """Mandatory pre-flight parity gate: compare max_block=11 `mid_5_8` vs locked features.py `max_block=8`."""
    from ..features import extract_single_pass_features, load_dinov2_encoder

    enc8 = load_dinov2_encoder("b14", device, max_block=8)
    ref = extract_single_pass_features(paths, enc8, device, preprocessing, batch_size=4, include_v1_v2=False)
    del enc8
    torch.cuda.empty_cache()

    enc11 = load_dinov2_encoder("b14", device, max_block=11)
    grp = extract_dinov2_block_groups_single_pass(
        paths, enc11, device, preprocessing, batch_size_392=4, batch_size_784=4
    )
    del enc11
    torch.cuda.empty_cache()

    mid_392, mid_784 = grp["mid_5_8"]
    ref_392, ref_784 = ref["sub_392"], ref["sub_784"]
    shape_ok = (mid_392.shape == ref_392.shape) and (mid_784.shape == ref_784.shape)
    diff_392 = float((mid_392.float() - ref_392.float()).abs().max().item()) if shape_ok else float("inf")
    diff_784 = float((mid_784.float() - ref_784.float()).abs().max().item()) if shape_ok else float("inf")
    # Bitwise / exact FP16 check (identical weights and forward up to block 8 -> expect 0.0 or <= 1e-3)
    exact_392 = bool(shape_ok and torch.equal(mid_392, ref_392))
    exact_784 = bool(shape_ok and torch.equal(mid_784, ref_784))
    passed = bool(shape_ok and diff_392 <= 1e-3 and diff_784 <= 1e-3)
    return {
        "passed": passed,
        "shape_ok": shape_ok,
        "shape_392": list(mid_392.shape),
        "shape_784": list(mid_784.shape),
        "exact_fp16_392": exact_392,
        "exact_fp16_784": exact_784,
        "max_abs_diff_392": diff_392,
        "max_abs_diff_784": diff_784,
    }


# ---------------------------------------------------------------------------
# Scoring & Statistical Helpers
# ---------------------------------------------------------------------------


def _metric_row(
    backbone: str,
    dataset: str,
    category: str,
    arm: str,
    budget: str,
    raw_bytes: int,
    feasible: bool,
    met: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _pct(v: Any) -> float:
        return float("nan") if v is None else 100.0 * float(v)

    row: dict[str, Any] = {
        "backbone": backbone,
        "dataset": dataset,
        "category": category,
        "arm": arm,
        "budget": budget,
        "raw_bytes": int(raw_bytes),
        "raw_kib": float(raw_bytes) / 1024.0,
        "feasible": int(bool(feasible)),
        "aupro_05_pct": _pct(met.get("aupro_05")),
        "aupro_30_pct": _pct(met.get("aupro_30")),
        "small_aupro_05_pct": _pct(met.get("small_aupro_05")),
        "small_frac_aupro_05_pct": _pct(met.get("small_frac_aupro_05")),
        "pixel_ap_pct": _pct(met.get("pixel_ap")),
        "pixel_auroc_pct": _pct(met.get("pixel_auroc")),
        "image_auroc_pct": _pct(met.get("image_auroc")),
    }
    if extra:
        row.update(extra)
    return row


def _score_single_scale_fp32_same_rank(
    spectrum: PCASpectrum,
    test_tokens: torch.Tensor,
    m_cols: int,
    side: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_eff = max(0, min(int(m_cols), spectrum.dim))
    u = spectrum.evecs[:, :m_eff] if side == "top" else spectrum.evecs[:, spectrum.dim - m_eff :]
    head = {
        "mu": spectrum.mu.to(device=device, dtype=torch.float32),
        "Q": u.to(device=device, dtype=torch.float32),
        "side": side,
        "dim": spectrum.dim,
        "m": m_eff,
        "codec": "fp32",
    }
    return score_multiscale_bank([test_tokens], {"header": {"sw": [1.0]}, "heads": [head]}, device)


def evaluate_single_scale_cross_family_category(
    backbone_tag: str,
    dataset: str,
    category: str,
    build_tokens: torch.Tensor,
    test_tokens: torch.Tensor,
    labels: np.ndarray,
    masks: np.ndarray,
    valid_loc: np.ndarray,
    device: torch.device,
    *,
    budget_bytes: int = 64 * 1024,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Run locked cross-family protocol on a single-scale (N, L, D) backbone."""
    ev = ExtendedLocalization(masks).on_device(device)
    spec = fit_pca_spectrum(build_tokens, device=device)
    _, cov_f64 = compute_build_cov_f64(build_tokens, device=device)

    norm_idx = np.flatnonzero(labels == 0)
    test_norm = test_tokens[torch.as_tensor(norm_idx, dtype=torch.long)] if norm_idx.size > 0 else test_tokens[:0]
    m_build = compute_second_moment_about_mu_f64(build_tokens, spec.mu, device=device)
    m_test_norm = compute_second_moment_about_mu_f64(test_norm, spec.mu, device=device)

    rows: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []
    saved_maps: dict[str, np.ndarray] = {
        "masks": masks.astype(np.uint8),
        "labels": labels.astype(np.int64),
        "valid_loc": valid_loc.astype(bool),
    }

    def _run_eval(
        arm: str,
        budget_lbl: str,
        raw_b: int,
        feas: bool,
        sc: torch.Tensor,
        mp: torch.Tensor,
        *,
        save_key: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        met = evaluate_predictions(labels, masks, sc, mp, device, evaluator=ev)
        r = _metric_row(backbone_tag, dataset, category, arm, budget_lbl, raw_b, feas, met, extra=extra)
        rows.append(r)
        if save_key is not None:
            saved_maps[save_key] = mp.detach().cpu().numpy().astype(np.float16)
        return r

    # 1. Float / INT8 full references
    enc_fp16 = encode_class_bank([spec], SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None, scale_weights=(1.0,)))
    sc_fp16, mp_fp16 = score_multiscale_bank([test_tokens], load_class_bank(enc_fp16["payload"], device), device)
    _run_eval("top_fp16_full", "full", enc_fp16["raw_bytes"], True, sc_fp16, mp_fp16, save_key="top_fp16_full", extra={"adaptive_side": spec.adaptive_side, "k_top": spec.k_top, "k_minor": spec.k_minor})

    enc_bp = encode_class_bank([spec], SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None, scale_weights=(1.0,)))
    sc_bp, mp_bp = score_multiscale_bank([test_tokens], load_class_bank(enc_bp["payload"], device), device)
    _run_eval("Bplus_full", "full", enc_bp["raw_bytes"], enc_bp["feasible"], sc_bp, mp_bp, save_key="Bplus_full", extra={"adaptive_side": spec.adaptive_side, "selected_side": enc_bp["header"]["scales"][0]["side"], "m_cols": enc_bp["header"]["scales"][0]["m"]})

    # 2. Forced-minor mechanism arms @64 KiB (identical source columns, rank & scales between C1 and S2)
    forced_specs: list[tuple[str, dict[str, Any]]] = [
        ("minor_raw_rtn", dict(side_mode="minor", transform="raw", solver="rtn")),
        ("minor_C1", dict(side_mode="minor", transform="left_dct", solver="rtn")),
        ("minor_S2", dict(side_mode="minor", transform="left_dct", solver="gptq", gamma=S2_GAMMA)),
    ]
    minor_m_ref = 0
    minor_encs: dict[str, dict[str, Any]] = {}
    minor_maps: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for arm_n, kw in forced_specs:
        enc_m = encode_stage8_subspace_bank([spec], [cov_f64], budget_bytes=budget_bytes, scale_weights=(1.0,), **kw)
        minor_encs[arm_n] = enc_m
        ld_m = load_class_bank(enc_m["payload"], device)
        sc_m, mp_m = score_multiscale_bank([test_tokens], ld_m, device)
        minor_maps[arm_n] = (sc_m, mp_m)
        m_c = int(enc_m["cols_per_scale"][0])
        if arm_n == "minor_S2":
            minor_m_ref = m_c
        hdr_m, arrs_m, _ = deserialize_class_bank(enc_m["payload"])
        u_pre = _reconstruct_pre_qr_basis_from_sc3b(hdr_m["scales"][0], arrs_m[0])
        dg = compute_basis_geometry_diagnostics(
            spec,
            enc_m["true_bases"][0],
            u_pre_qr=u_pre,
            q_mat=ld_m["heads"][0]["Q"],
            m_build=m_build,
            m_test_normal=m_test_norm,
            side="minor",
            device=device,
        )
        row_m = _run_eval(
            arm_n,
            "64k",
            enc_m["raw_bytes"],
            enc_m["feasible"],
            sc_m,
            mp_m,
            save_key=f"{arm_n}_64k",
            extra={
                "adaptive_side": spec.adaptive_side,
                "selected_side": "minor",
                "m_cols": m_c,
                "post_qr_build_ratio": dg.get("post_qr_build_energy_ratio"),
                "post_qr_test_ratio": dg.get("post_qr_test_normal_energy_ratio"),
            },
        )
        diags.append({"backbone": backbone_tag, "dataset": dataset, "category": category, "arm": arm_n, "budget": "64k", "aupro_05_pct": row_m["aupro_05_pct"], **dg})

    # Exact FP32 same-rank minor reference at the exact 64 KiB rank
    sc_msr, mp_msr = _score_single_scale_fp32_same_rank(spec, test_tokens, minor_m_ref, "minor", device)
    _run_eval("minor_fp32_same_rank", "64k", 0, True, sc_msr, mp_msr, save_key="minor_fp32_sr_64k", extra={"adaptive_side": spec.adaptive_side, "selected_side": "minor", "m_cols": minor_m_ref})

    # 3. Matched-budget Top 4-bit controls @64 KiB (A5: S1 MSE-clip & S2 GPTQ)
    enc_ts1 = encode_stage8_subspace_bank([spec], [cov_f64], budget_bytes=budget_bytes, scale_weights=(1.0,), side_mode="top", transform="left_dct", solver="rtn", use_s1_clip=True)
    ld_ts1 = load_class_bank(enc_ts1["payload"], device)
    sc_ts1, mp_ts1 = score_multiscale_bank([test_tokens], ld_ts1, device)
    _run_eval("top_left_dct_s1", "64k", enc_ts1["raw_bytes"], enc_ts1["feasible"], sc_ts1, mp_ts1, save_key="top_s1_64k", extra={"adaptive_side": spec.adaptive_side, "selected_side": "top", "m_cols": enc_ts1["cols_per_scale"][0]})

    enc_ts2 = encode_stage8_subspace_bank([spec], [cov_f64], budget_bytes=budget_bytes, scale_weights=(1.0,), side_mode="top", transform="left_dct", solver="gptq", gamma=S2_GAMMA)
    ld_ts2 = load_class_bank(enc_ts2["payload"], device)
    sc_ts2, mp_ts2 = score_multiscale_bank([test_tokens], ld_ts2, device)
    _run_eval("top_left_dct_s2", "64k", enc_ts2["raw_bytes"], enc_ts2["feasible"], sc_ts2, mp_ts2, save_key="top_s2_64k", extra={"adaptive_side": spec.adaptive_side, "selected_side": "top", "m_cols": enc_ts2["cols_per_scale"][0]})

    # 4. Adaptive-policy deployment arms @64 KiB:
    #    - When adaptive_side == "minor": uses minor_C1 vs minor_S2
    #    - When adaptive_side == "top": uses identical top_left_dct_s1 in both arms (no S2 misapplication!)
    if spec.adaptive_side == "minor":
        sc_ac1, mp_ac1 = minor_maps["minor_C1"]
        rb_ac1, feas_ac1, m_ac1 = minor_encs["minor_C1"]["raw_bytes"], minor_encs["minor_C1"]["feasible"], minor_encs["minor_C1"]["cols_per_scale"][0]
        sc_as2, mp_as2 = minor_maps["minor_S2"]
        rb_as2, feas_as2, m_as2 = minor_encs["minor_S2"]["raw_bytes"], minor_encs["minor_S2"]["feasible"], minor_encs["minor_S2"]["cols_per_scale"][0]
    else:
        sc_ac1, mp_ac1 = sc_ts1, mp_ts1
        rb_ac1, feas_ac1, m_ac1 = enc_ts1["raw_bytes"], enc_ts1["feasible"], enc_ts1["cols_per_scale"][0]
        sc_as2, mp_as2 = sc_ts1, mp_ts1
        rb_as2, feas_as2, m_as2 = enc_ts1["raw_bytes"], enc_ts1["feasible"], enc_ts1["cols_per_scale"][0]

    _run_eval("adaptive_C1", "64k", rb_ac1, feas_ac1, sc_ac1, mp_ac1, save_key="adaptive_C1_64k", extra={"adaptive_side": spec.adaptive_side, "selected_side": spec.adaptive_side, "m_cols": m_ac1})
    _run_eval("adaptive_S2", "64k", rb_as2, feas_as2, sc_as2, mp_as2, save_key="adaptive_S2_64k", extra={"adaptive_side": spec.adaptive_side, "selected_side": spec.adaptive_side, "m_cols": m_as2})

    return rows, diags, saved_maps


def _run_paired_dev27_bootstrap_and_class_stats(
    rows: list[dict[str, Any]],
    map_files: dict[tuple[str, str], Path],
    contrasts: list[tuple[str, tuple[str, str], tuple[str, str], str, str]],
    *,
    n_resamples: int,
    seed: int = STAGE8B_ROOT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run BOTH 10k paired image-cluster bootstrap AND stratified class-level BCa/sign-flip/W-T-L."""
    boot_out: list[dict[str, Any]] = []
    class_out: list[dict[str, Any]] = []

    row_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        k = (str(r["dataset"]), str(r["category"]), str(r["arm"]), str(r["budget"]))
        if k not in row_index:
            row_index[k] = r

    for c_idx, (cname, (arm_a, bud_a), (arm_b, bud_b), mkey_a, mkey_b) in enumerate(contrasts):
        # 1) Image-cluster bootstrap (0.5*MVTec + 0.5*VisA)
        mv_items, vi_items = [], []
        for ds, cat in DEV_PAIRS:
            p = map_files.get((ds, cat))
            if p is None or not p.is_file():
                continue
            with np.load(p) as z:
                if mkey_a not in z.files or mkey_b not in z.files:
                    continue
                item = {
                    "category": f"{ds}__{cat}",
                    "masks": z["masks"].astype(bool),
                    "labels": z["labels"].astype(np.int64),
                    "valid_loc": z["valid_loc"].astype(bool),
                    "maps_a": z[mkey_a].astype(np.float32),
                    "maps_b": z[mkey_b].astype(np.float32),
                }
            if ds == "mvtec_ad":
                mv_items.append(item)
            else:
                vi_items.append(item)
        if mv_items and vi_items:
            b_mv = paired_image_bootstrap(mv_items, n_resamples=n_resamples, seed=seed + 100 * c_idx)
            b_vi = paired_image_bootstrap(vi_items, n_resamples=n_resamples, seed=seed + 100 * c_idx + 1)
            m_len = min(len(b_mv["macro_samples_pp"]), len(b_vi["macro_samples_pp"]))
            comb = 0.5 * b_mv["macro_samples_pp"][:m_len] + 0.5 * b_vi["macro_samples_pp"][:m_len]
            lo, hi = float(np.percentile(comb, 2.5)), float(np.percentile(comb, 97.5))
            verdict = "WIN" if lo > 0.5 else ("LOSS" if hi < -0.5 else ("EQUIVALENT" if (lo >= -0.5 and hi <= 0.5) else "INCONCLUSIVE"))
            boot_out.append({
                "contrast": cname,
                "mvtec_mean_pp": float(b_mv["macro_delta_mean_pp"]),
                "visa_mean_pp": float(b_vi["macro_delta_mean_pp"]),
                "dev_equal_macro_mean_pp": float(np.mean(comb)),
                "ci95_low_pp": lo,
                "ci95_high_pp": hi,
                "verdict_050": verdict,
                "n_resamples": int(m_len),
            })

        # 2) Stratified class-level inference (both equal-macro 0.5/0.5 AND unweighted 15/27 vs 12/27)
        for metric_key in ("aupro_05_pct", "aupro_30_pct", "image_auroc_pct"):
            d_by_s: dict[str, dict[str, float]] = {"mvtec_ad": {}, "visa": {}}
            for ds, cat in DEV_PAIRS:
                ra = row_index.get((ds, cat, arm_a, bud_a))
                rb = row_index.get((ds, cat, arm_b, bud_b))
                if ra is None or rb is None:
                    continue
                va, vb = float(ra.get(metric_key, float("nan"))), float(rb.get(metric_key, float("nan")))
                if math.isfinite(va) and math.isfinite(vb):
                    d_by_s[ds][cat] = va - vb
            if d_by_s["mvtec_ad"] and d_by_s["visa"]:
                st_eq = stratified_class_level_inference(
                    d_by_s, stratum_weights={"mvtec_ad": 0.5, "visa": 0.5}, n_resamples=n_resamples, tie_margin_pp=0.50, seed=seed + 200 * c_idx
                )
                st_unw = stratified_class_level_inference(
                    d_by_s,
                    stratum_weights={"mvtec_ad": float(len(d_by_s["mvtec_ad"])), "visa": float(len(d_by_s["visa"]))},
                    n_resamples=n_resamples,
                    tie_margin_pp=0.50,
                    seed=seed + 200 * c_idx + 1,
                )
                class_out.append({
                    "contrast": cname,
                    "metric": metric_key,
                    "equal_macro": st_eq,
                    "unweighted_27": st_unw,
                })
    return boot_out, class_out


# ---------------------------------------------------------------------------
# MODE 1: Cross-Family Backbones (WideResNet-50-2 & CLIP ViT-B/16)
# ---------------------------------------------------------------------------


def run_cross_family(
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    backbones: tuple[str, ...] = ("wrn50", "clip_b16"),
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    cf_dir = out_dir / CROSS_FAMILY_SUBDIR / "cross_family_dev27"
    cf_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session2_cross_family")

    print("\n=== [STAGE 8B] Cross-Family Backbone Generalization (Dev-27) ===", flush=True)
    backbone_summaries: dict[str, Any] = {}
    primary_p_for_holm: dict[str, float] = {}

    for b_key in backbones:
        if b_key == "wrn50":
            model, b_meta = load_wrn50_extractor(device)
            extract_fn = extract_wrn50_tokens
        elif b_key == "clip_b16":
            model, b_meta = load_clip_vit_extractor(device)
            extract_fn = extract_clip_vit_tokens
        else:
            raise ValueError(f"Unknown cross-family backbone: {b_key}")

        print(f"\n  --- Backbone: {b_key} ({b_meta['backbone']}, D={b_meta['dim']}, {b_meta['patch_grid']}) ---", flush=True)
        maps_dir = cf_dir / f"maps_{b_key}"
        maps_dir.mkdir(parents=True, exist_ok=True)
        b_rows: list[dict[str, Any]] = []
        b_diags: list[dict[str, Any]] = []
        map_files: dict[tuple[str, str], Path] = {}

        for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
            uid = f"cf__{b_key}__{ds}__{cat}"
            kspec = {"protocol": CROSS_FAMILY_PROTOCOL_VERSION, "backbone": b_key, "dataset": ds, "category": cat, "v": 1}
            npz_p = maps_dir / f"{ds}__{cat}.npz"
            map_files[(ds, cat)] = npz_p

            cached = ckpt.load(uid, kspec)
            if cached is not None and npz_p.is_file():
                print(f"    [{idx_cat+1:02d}/27] RESUME {b_key} {ds}/{cat}", flush=True)
                b_rows.extend(cached["rows"])
                b_diags.extend(cached["diags"])
                continue

            t0 = perf_counter()
            print(f"    [{idx_cat+1:02d}/27] RUN {b_key} {ds}/{cat}...", flush=True)
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
            b_tok = extract_fn(sp["splits"]["build"]["paths"], model, device, sp["preprocessing"])
            t_tok = extract_fn(sp["splits"]["test"]["paths"], model, device, sp["preprocessing"])

            c_rows, c_diags, saved_maps = evaluate_single_scale_cross_family_category(
                b_key, ds, cat, b_tok, t_tok, sp["labels"], sp["masks"], sp["valid_loc"], device, budget_bytes=64 * 1024
            )
            np.savez_compressed(npz_p, **saved_maps)
            ckpt.save(uid, kspec, {"rows": c_rows, "diags": c_diags})
            b_rows.extend(c_rows)
            b_diags.extend(c_diags)
            del b_tok, t_tok, saved_maps
            torch.cuda.empty_cache()
            gc.collect()
            print(f"           done in {perf_counter() - t0:.1f}s", flush=True)

        _write_csv(cf_dir / f"stage8b_{b_key}_dev27.csv", b_rows)
        _write_csv(cf_dir / f"stage8b_{b_key}_diagnostics.csv", b_diags)

        contrasts = [
            (f"{b_key}_64k_minorS2_vs_minorC1", ("minor_S2", "64k"), ("minor_C1", "64k"), "minor_S2_64k", "minor_C1_64k"),
            (f"{b_key}_64k_minorS2_vs_minorRawRTN", ("minor_S2", "64k"), ("minor_raw_rtn", "64k"), "minor_S2_64k", "minor_raw_rtn_64k"),
            (f"{b_key}_64k_minorS2_vs_topS1", ("minor_S2", "64k"), ("top_left_dct_s1", "64k"), "minor_S2_64k", "top_s1_64k"),
            (f"{b_key}_64k_minorS2_vs_topS2", ("minor_S2", "64k"), ("top_left_dct_s2", "64k"), "minor_S2_64k", "top_s2_64k"),
            (f"{b_key}_64k_adaptiveS2_vs_adaptiveC1", ("adaptive_S2", "64k"), ("adaptive_C1", "64k"), "adaptive_S2_64k", "adaptive_C1_64k"),
        ]
        boots, cls_stats = _run_paired_dev27_bootstrap_and_class_stats(
            b_rows, map_files, contrasts, n_resamples=n_bootstrap, seed=STAGE8B_ROOT_SEED + (0 if b_key == "wrn50" else 5000)
        )
        _write_json(cf_dir / f"stage8b_{b_key}_bootstrap.json", boots)
        _write_json(cf_dir / f"stage8b_{b_key}_class_stats.json", cls_stats)

        # Record adaptive routing counts & primary sign-flip p-value for Holm across backbones
        n_minor_route = sum(1 for r in b_rows if r["arm"] == "adaptive_S2" and r.get("adaptive_side") == "minor")
        n_top_route = sum(1 for r in b_rows if r["arm"] == "adaptive_S2" and r.get("adaptive_side") == "top")
        for st in cls_stats:
            if st["contrast"] == f"{b_key}_64k_minorS2_vs_minorC1" and st["metric"] == "aupro_05_pct":
                primary_p_for_holm[b_key] = float(st["equal_macro"]["signflip_p_two_sided"])

        backbone_summaries[b_key] = {
            "meta": b_meta,
            "adaptive_route_counts": {"minor": n_minor_route, "top": n_top_route},
            "bootstrap": boots,
        }
        del model
        torch.cuda.empty_cache()
        gc.collect()

    summary = {
        "protocol_version": CROSS_FAMILY_PROTOCOL_VERSION,
        "runtime": get_runtime_fingerprint(),
        "primary_signflip_p_raw": primary_p_for_holm,
        "primary_signflip_p_holm": holm_bonferroni_adjust(primary_p_for_holm),
        "backbones": backbone_summaries,
    }
    _write_json(cf_dir / "stage8b_cross_family_summary.json", summary)
    print("=== [STAGE 8B CROSS-FAMILY COMPLETE] ===", flush=True)
    return summary


# ---------------------------------------------------------------------------
# MODE 2: DINOv2-B/14 Block-Group Ablation (early 1..4 / mid 5..8 / late 8..11)
# ---------------------------------------------------------------------------


def run_dino_blocks_ablation(
    datasets_dir: Path,
    manifests_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    blk_dir = out_dir / CROSS_FAMILY_SUBDIR / "dino_blocks_dev27"
    blk_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = blk_dir / "maps_blocks"
    maps_dir.mkdir(parents=True, exist_ok=True)
    ckpt = AtomicDriveCheckpoint(out_dir / "checkpoints" / "session2_dino_blocks")

    print("\n=== [STAGE 8B] DINOv2-B/14 Block-Group Ablation (early 1..4 / mid 5..8 / late 8..11) ===", flush=True)

    # Mandatory pre-flight parity gate on sentinel bottle images
    bottle_sp = load_locked_manifest_split(manifests_dir / "mvtec_ad" / "bottle.json", datasets_dir / "mvtec_ad")
    sentinel_paths = bottle_sp["splits"]["build"]["paths"][:4]
    parity = verify_dino_mid_group_parity_gate(sentinel_paths, bottle_sp["preprocessing"], device)
    _write_json(blk_dir / "dino_mid_parity_gate.json", parity)
    print(f"  [PARITY GATE mid_5_8 vs locked features.py] passed={parity['passed']} (diff_392={parity['max_abs_diff_392']:.2e}, diff_784={parity['max_abs_diff_784']:.2e})", flush=True)
    if not parity["passed"]:
        raise RuntimeError(f"DINOv2 mid_5_8 parity gate FAILED: {parity}")

    from ..features import load_dinov2_encoder

    encoder = load_dinov2_encoder("b14", device, max_block=11)
    all_rows: list[dict[str, Any]] = []
    all_diags: list[dict[str, Any]] = []
    map_files: dict[tuple[str, str], Path] = {}

    for idx_cat, (ds, cat) in enumerate(DEV_PAIRS):
        uid = f"dinoblk__{ds}__{cat}"
        kspec = {"protocol": CROSS_FAMILY_PROTOCOL_VERSION, "dataset": ds, "category": cat, "groups": list(DINO_BLOCK_GROUPS.keys()), "v": 1}
        npz_p = maps_dir / f"{ds}__{cat}.npz"
        map_files[(ds, cat)] = npz_p

        cached = ckpt.load(uid, kspec)
        if cached is not None and npz_p.is_file():
            print(f"  [{idx_cat+1:02d}/27] RESUME dino_blocks {ds}/{cat}", flush=True)
            all_rows.extend(cached["rows"])
            all_diags.extend(cached["diags"])
            continue

        t0 = perf_counter()
        print(f"  [{idx_cat+1:02d}/27] RUN dino_blocks {ds}/{cat}...", flush=True)
        sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds)
        tmp_mm = Path("/content/tmp_stage8b_blocks") / f"{ds}__{cat}"
        shutil.rmtree(tmp_mm, ignore_errors=True)

        b_groups = extract_dinov2_block_groups_single_pass(
            sp["splits"]["build"]["paths"], encoder, device, sp["preprocessing"], batch_size_392=8, batch_size_784=4, memmap_dir=tmp_mm / "build"
        )
        t_groups = extract_dinov2_block_groups_single_pass(
            sp["splits"]["test"]["paths"], encoder, device, sp["preprocessing"], batch_size_392=8, batch_size_784=4, memmap_dir=tmp_mm / "test"
        )
        labels, masks = sp["labels"], sp["masks"]
        ev = ExtendedLocalization(masks).on_device(device)
        norm_idx = np.flatnonzero(labels == 0)

        c_rows: list[dict[str, Any]] = []
        c_diags: list[dict[str, Any]] = []
        saved_maps: dict[str, np.ndarray] = {
            "masks": masks.astype(np.uint8),
            "labels": labels.astype(np.int64),
            "valid_loc": sp["valid_loc"].astype(bool),
        }

        for gname, b_tuple in DINO_BLOCK_GROUPS.items():
            b_t = b_groups[gname]
            t_t = t_groups[gname]
            sps = [fit_pca_spectrum(t, device=device) for t in b_t]
            covs = [compute_build_cov_f64(t, device=device)[1] for t in b_t]
            tn_t = [t[torch.as_tensor(norm_idx, dtype=torch.long)] if norm_idx.size > 0 else t[:0] for t in t_t]
            m_bs = [compute_second_moment_about_mu_f64(t, s.mu, device=device) for t, s in zip(b_t, sps, strict=True)]
            m_ts = [compute_second_moment_about_mu_f64(t, s.mu, device=device) for t, s in zip(tn_t, sps, strict=True)]

            arms_blk = [
                ("top_fp16_full", "full", encode_class_bank(sps, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))),
                ("Bplus_full", "full", encode_class_bank(sps, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=None))),
                ("minor_raw_rtn", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, side_mode="minor", transform="raw", solver="rtn")),
                ("C1_64k", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, side_mode="adaptive", transform="left_dct", solver="rtn")),
                ("S2_64k", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, side_mode="adaptive", transform="left_dct", solver="gptq", gamma=S2_GAMMA)),
                ("top_s1_64k", "64k", encode_stage8_subspace_bank(sps, covs, budget_bytes=64 * 1024, side_mode="top", transform="left_dct", solver="rtn", use_s1_clip=True)),
                ("S2_full", "full", encode_stage8_subspace_bank(sps, covs, budget_bytes=None, side_mode="adaptive", transform="left_dct", solver="gptq", gamma=S2_GAMMA)),
            ]
            for arm_n, b_lbl, enc_a in arms_blk:
                ld_a = load_class_bank(enc_a["payload"], device)
                sc_a, mp_a = score_multiscale_bank(t_t, ld_a, device)
                met_a = evaluate_predictions(labels, masks, sc_a, mp_a, device, evaluator=ev)
                c_rows.append(
                    _metric_row(
                        f"dinov2_b14_{gname}", ds, cat, f"{gname}__{arm_n}", b_lbl, enc_a["raw_bytes"], enc_a["feasible"], met_a,
                        extra={
                            "block_group": gname,
                            "blocks": ",".join(map(str, b_tuple)),
                            "k_top_392": sps[0].k_top,
                            "k_top_784": sps[1].k_top,
                            "adaptive_side_392": sps[0].adaptive_side,
                            "adaptive_side_784": sps[1].adaptive_side,
                        },
                    )
                )
                if arm_n in ("top_fp16_full", "C1_64k", "S2_64k", "S2_full"):
                    saved_maps[f"{gname}__{arm_n}"] = mp_a.detach().cpu().numpy().astype(np.float16)

                if arm_n in ("minor_raw_rtn", "C1_64k", "S2_64k"):
                    hdr_a, arrs_a, _ = deserialize_class_bank(enc_a["payload"])
                    for s_i, s_lbl in ((0, "392"), (1, "784")):
                        u_pre = _reconstruct_pre_qr_basis_from_sc3b(hdr_a["scales"][s_i], arrs_a[s_i])
                        side_s = str(hdr_a["scales"][s_i]["side"])
                        dg = compute_basis_geometry_diagnostics(
                            sps[s_i],
                            enc_a["true_bases"][s_i],
                            u_pre_qr=u_pre,
                            q_mat=ld_a["heads"][s_i]["Q"],
                            m_build=m_bs[s_i],
                            m_test_normal=m_ts[s_i],
                            side=side_s,
                            device=device,
                        )
                        c_diags.append({"block_group": gname, "scale": s_lbl, "dataset": ds, "category": cat, "arm": arm_n, **dg})

        np.savez_compressed(npz_p, **saved_maps)
        ckpt.save(uid, kspec, {"rows": c_rows, "diags": c_diags})
        all_rows.extend(c_rows)
        all_diags.extend(c_diags)
        del b_groups, t_groups, ev, saved_maps
        shutil.rmtree(tmp_mm, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()
        print(f"         done in {perf_counter() - t0:.1f}s", flush=True)

    _write_csv(blk_dir / "stage8b_dino_blocks_dev27.csv", all_rows)
    _write_csv(blk_dir / "stage8b_dino_blocks_diagnostics.csv", all_diags)

    contrasts = [
        ("BLK_mid_vs_early_S2_64k", ("mid_5_8__S2_64k", "64k"), ("early_1_4__S2_64k", "64k"), "mid_5_8__S2_64k", "early_1_4__S2_64k"),
        ("BLK_mid_vs_late_S2_64k", ("mid_5_8__S2_64k", "64k"), ("late_8_11__S2_64k", "64k"), "mid_5_8__S2_64k", "late_8_11__S2_64k"),
        ("BLK_mid_vs_early_FP16", ("mid_5_8__top_fp16_full", "full"), ("early_1_4__top_fp16_full", "full"), "mid_5_8__top_fp16_full", "early_1_4__top_fp16_full"),
        ("BLK_mid_vs_late_FP16", ("mid_5_8__top_fp16_full", "full"), ("late_8_11__top_fp16_full", "full"), "mid_5_8__top_fp16_full", "late_8_11__top_fp16_full"),
        ("BLK_early_S2_vs_C1_64k", ("early_1_4__S2_64k", "64k"), ("early_1_4__C1_64k", "64k"), "early_1_4__S2_64k", "early_1_4__C1_64k"),
        ("BLK_mid_S2_vs_C1_64k", ("mid_5_8__S2_64k", "64k"), ("mid_5_8__C1_64k", "64k"), "mid_5_8__S2_64k", "mid_5_8__C1_64k"),
        ("BLK_late_S2_vs_C1_64k", ("late_8_11__S2_64k", "64k"), ("late_8_11__C1_64k", "64k"), "late_8_11__S2_64k", "late_8_11__C1_64k"),
    ]
    boots, cls_stats = _run_paired_dev27_bootstrap_and_class_stats(
        all_rows, map_files, contrasts, n_resamples=n_bootstrap, seed=STAGE8B_ROOT_SEED + 9000
    )
    _write_json(blk_dir / "stage8b_dino_blocks_bootstrap.json", boots)
    _write_json(blk_dir / "stage8b_dino_blocks_class_stats.json", cls_stats)
    summary = {
        "protocol_version": CROSS_FAMILY_PROTOCOL_VERSION,
        "runtime": get_runtime_fingerprint(),
        "parity_gate": parity,
        "block_groups": {k: list(v) for k, v in DINO_BLOCK_GROUPS.items()},
        "shared_block_note": "mid_5_8 and late_8_11 share block 8 to hold aggregation size fixed at 4 blocks.",
        "bootstrap": boots,
    }
    _write_json(blk_dir / "stage8b_dino_blocks_summary.json", summary)
    print("=== [STAGE 8B DINO BLOCKS COMPLETE] ===", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="SC203 Stage 8B Cross-Family & Block-Group Runner")
    parser.add_argument("--mode", required=True, choices=("cross_family", "dino_blocks", "all"))
    parser.add_argument("--drive-out", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", default=["wrn50", "clip_b16"], choices=("wrn50", "clip_b16"))
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.drive_out / STAGE8_OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    lock_manifest_path = _resolve_lock_manifest(args.drive_out)
    lock_sha_before = _sha256_file(lock_manifest_path)
    verify_stage4_core_hashes(lock_manifest_path)

    if args.mode in ("cross_family", "all"):
        run_cross_family(
            args.datasets_dir, args.manifests_dir, out_dir, device, backbones=tuple(args.backbones), n_bootstrap=args.bootstrap
        )
    if args.mode in ("dino_blocks", "all"):
        run_dino_blocks_ablation(args.datasets_dir, args.manifests_dir, out_dir, device, n_bootstrap=args.bootstrap)

    lock_sha_after = _sha256_file(lock_manifest_path)
    if lock_sha_after != lock_sha_before:
        raise RuntimeError("Stage 4 lock manifest changed during Stage 8B execution!")
    verify_stage4_core_hashes(lock_manifest_path)
    print(f"[STAGE 8B INTEGRITY OK] mode={args.mode}, stage4_lock={lock_sha_after[:16]}...", flush=True)


if __name__ == "__main__":
    main()
