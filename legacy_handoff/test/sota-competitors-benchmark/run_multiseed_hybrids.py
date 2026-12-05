"""Run 5-seed (0..4) evaluation of all 6 Team Hybrids across MVTec AD, KolektorSDD2, and VisA under locked 10-metric protocol."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from common import (
    BTAD_CATEGORIES,
    CATEGORIES,
    ENCODERS_DIR,
    HYBRID_DIR,
    ROOT,
    TEST_ROOT,
    VISA_CATEGORIES,
    evaluate_predictions,
    load_btad_split,
    load_kolektor_split,
    load_mvtec_split,
    load_visa_split,
    save_json,
    setup_project_paths,
    start_device,
)

setup_project_paths()
for extra in (HYBRID_DIR, HYBRID_DIR / "src" / "advanced", ROOT.parent / "cg-mix-experiment"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from advanced import DENSE, GRIDS, HEADS, IMAGE, RECIPES, Predictor, compact_wrn_embeddings, encode_dino, encode_tensors, encoders, moments  # noqa: E402
from benchmark import coreset  # noqa: E402
from benchmark_ensemble import METHODS as ENSEMBLE_METHODS, assemble, pack_centers  # noqa: E402
from cg_mix import HEAD_SPECS, assemble_zip_archive, build_normal_pool, compute_scale, pack_head_bank, select_coreset  # noqa: E402
from cluster_centroids import fit_centroids  # noqa: E402
from compression import Bank, fit_bank  # noqa: E402
from experiment import Scorer  # noqa: E402
from fast_inference import ordered_prefetch  # noqa: E402
from harmonize_hybrids import extract_hybrid_test_features, score_hybrid_predictor  # noqa: E402
from metrics_ext import ExtendedLocalization  # noqa: E402
from optimize_banks import repack, repack_npz  # noqa: E402
from raw_scores import CosineBank, batches, full_frame_views, views  # noqa: E402
from run_mvtec import evaluate_predictor as cgmix_evaluate_predictor  # noqa: E402
from score_tuning import calibrate  # noqa: E402
from search_50 import TrialPredictor, package as package_trial  # noqa: E402

OUT_DIR = ROOT / "outputs" / "multiseed"
SEEDS = (0, 1, 2, 3, 4)
ADV_MODELS_DIR = TEST_ROOT / "patchcore-compression" / "PatchCore-Advanced" / "results" / "models"


def normal_pool_seeded(paths: list[Path], encoder: tuple, device: torch.device, seed: int, preprocess_fn) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(paths), min(48, len(paths)), replace=False))
    sample = [paths[i] for i in indices]
    pools = {head: [] for head in HEADS}
    generator = torch.Generator(device=device).manual_seed(seed)
    wrn, dino = encoder

    def prepare(batch):
        low, high = zip(*(preprocess_fn(p) for p in batch), strict=True)
        return torch.stack(low), torch.stack(high)

    for low, high in ordered_prefetch(batches(sample, 4), prepare, workers=3):
        cap = (8192 * len(low) + len(sample) - 1) // len(sample)
        fine, coarse = compact_wrn_embeddings(encode_tensors(low, wrn, device, True))
        mid, deep = encode_dino(high, dino, device)
        for head, rows in zip(HEADS, (fine, coarse, mid, deep), strict=True):
            order = torch.randperm(len(rows), device=device, generator=generator)[:cap]
            pools[head].append(rows.index_select(0, order))
    return {head: torch.cat(rows)[:8192] for head, rows in pools.items()}


def replacement_heads_seeded(
    payload: bytes,
    pools: dict[str, torch.Tensor],
    configurations: list[str],
    device: torch.device,
    seed: int,
):
    overrides = {(head, spec) for variant in configurations for head, spec in ENSEMBLE_METHODS[variant].items()}
    archives, scorers, fits = {}, {}, {}
    with ZipFile(BytesIO(payload)) as original:
        for head, spec in sorted(overrides):
            anchors, size, method = spec
            name = f"{head}.npz.xz"
            with np.load(BytesIO(repack_read(original, name)), allow_pickle=False) as arrays:
                bank = Bank.from_fields(arrays)
                metadata = {key: arrays[key] for key in ("cal_center", "cal_scale") if key in arrays}
            codes = bank.bank[:anchors]
            if size:
                fit_key = (head, size, method, seed)
                if fit_key not in fits:
                    fitted = fit_centroids(pools[head], size, seed, ema=method == "ema")
                    fits[fit_key] = pack_centers(fitted, bank)
                codes = np.concatenate((codes, fits[fit_key]))
            bank.bank = codes
            with np.load(BytesIO(bank.serialize()), allow_pickle=False) as arrays:
                buf = BytesIO()
                np.savez(buf, **dict(arrays), **metadata)
            raw = buf.getvalue()
            archives[head, spec] = repack_npz(raw)
            scorers[head, spec] = (
                Scorer(raw, DENSE if head == "fine" else IMAGE, device, (GRIDS[head],) * 2)
                if head in ("fine", "coarse")
                else CosineBank(raw, device, npz=True)
            )
    return archives, scorers


def repack_read(archive: ZipFile, name: str) -> bytes:
    import lzma
    return lzma.decompress(archive.read(name))


def score_raw_split_feats(
    baseline: Predictor,
    replacements: dict,
    feats: dict[str, torch.Tensor],
    device: torch.device,
    n_imgs: int,
) -> dict:
    parts = {(head, None): [] for head in HEADS}
    parts.update({key: [] for key in replacements})
    grids = {"fine": 56 * 56, "coarse": 28 * 28, "mid": 28 * 28, "deep": 28 * 28}
    for s in range(0, n_imgs, 16):
        e = min(n_imgs, s + 16)
        for head in HEADS:
            per_img = grids[head]
            sl = feats[head][s * per_img : e * per_img].to(device=device, dtype=torch.float32)
            parts[head, None].append(baseline.raw_head(head, sl))
        for (head, spec), scorer in replacements.items():
            per_img = grids[head]
            sl = feats[head][s * per_img : e * per_img].to(device=device, dtype=torch.float32)
            parts[head, spec].append(scorer.raw(sl) if head in ("fine", "coarse") else scorer.scores(sl))
    return {key: torch.cat(vals) for key, vals in parts.items()}


def eval_mvtec_5seeds(device: torch.device, encoder: tuple, cats: list[str]) -> None:
    per_cat_dir = OUT_DIR / "mvtec_per_cat"
    per_cat_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for cat in cats:
        dest_cat = per_cat_dir / f"{cat}.json"
        if dest_cat.exists():
            all_rows.extend(json.loads(dest_cat.read_text(encoding="utf-8")))
            continue

        split = load_mvtec_split(cat)
        build_paths = split["splits"]["build"]["paths"]
        cal_paths = split["splits"]["calibration"]["paths"]
        test_paths = split["splits"]["test"]["paths"]
        n_test = len(test_paths)
        evaluator = ExtendedLocalization(split["masks"]).on_device(device)

        cal_feats = extract_hybrid_test_features(cal_paths, encoder, device, views)
        test_feats = extract_hybrid_test_features(test_paths, encoder, device, views)

        cat_rows = []
        for seed in SEEDS:
            # 1. hybrid-compact-mid
            hcm_path = ADV_MODELS_DIR / cat / str(seed) / "hybrid-compact-mid.zip"
            hcm_payload = hcm_path.read_bytes()
            hcm_model = Predictor(hcm_payload, "hybrid-compact-mid", device)
            img_s, maps = score_hybrid_predictor(hcm_model, test_feats, device, n_test)
            met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
            cat_rows.append({
                "dataset": "mvtec_ad", "model": "hybrid-compact-mid", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(hcm_payload), "backbone_bytes": 52418000, **met,
            })
            del hcm_model, img_s, maps

            # 2. hybrid-agreement-compact
            if seed == 0:
                compact_payload = (HYBRID_DIR / "models" / "banks-compact" / f"{cat}.zip").read_bytes()
            else:
                raw_ha = (ADV_MODELS_DIR / cat / str(seed) / "hybrid-agreement.zip").read_bytes()
                compact_payload = repack(raw_ha)
            baseline = Predictor(compact_payload, "hybrid-agreement", device)
            img_s, maps = score_hybrid_predictor(baseline, test_feats, device, n_test)
            met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
            cat_rows.append({
                "dataset": "mvtec_ad", "model": "hybrid-agreement-compact", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(compact_payload), "backbone_bytes": 52418000, **met,
            })
            del img_s, maps

            # 3. compact__fine-context (weights over compact_payload; no extra foundation banks needed)
            if seed == 0:
                fc_payload = (HYBRID_DIR / "outputs" / "search-50" / "final-banks" / "compact__fine-context" / f"{cat}.zip").read_bytes()
            else:
                fc_payload = package_trial(compact_payload, {}, {}, "fine-context")
            fc_model = TrialPredictor(fc_payload, device)
            img_s, maps = score_hybrid_predictor(fc_model, test_feats, device, n_test)
            met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
            cat_rows.append({
                "dataset": "mvtec_ad", "model": "compact__fine-context", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(fc_payload), "backbone_bytes": 52418000, **met,
            })
            del fc_model, img_s, maps

            # 4 & 5. mix-dino & mix-all
            if seed == 0:
                for variant in ("mix-dino", "mix-all"):
                    v_payload = (HYBRID_DIR / "outputs" / "ensemble" / "banks" / variant / f"{cat}.zip").read_bytes()
                    v_model = Predictor(v_payload, "hybrid-agreement", device)
                    img_s, maps = score_hybrid_predictor(v_model, test_feats, device, n_test)
                    met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
                    cat_rows.append({
                        "dataset": "mvtec_ad", "model": variant, "category": cat, "seed": seed,
                        "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                        "artifact_bytes": len(v_payload), "backbone_bytes": 52418000, **met,
                    })
                    del v_model, img_s, maps
            else:
                mix_pools = normal_pool_seeded(build_paths, encoder, device, seed, views)
                fitted_xz, rep_scorers = replacement_heads_seeded(compact_payload, mix_pools, ["mix-dino", "mix-all"], device, seed)
                cal_raw = score_raw_split_feats(baseline, rep_scorers, cal_feats, device, len(cal_paths))
                for variant in ("mix-dino", "mix-all"):
                    overrides = ENSEMBLE_METHODS[variant]
                    v_payload = assemble(compact_payload, fitted_xz, overrides, cal_raw, baseline, rep_scorers)
                    v_model = Predictor(v_payload, "hybrid-agreement", device)
                    img_s, maps = score_hybrid_predictor(v_model, test_feats, device, n_test)
                    met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
                    cat_rows.append({
                        "dataset": "mvtec_ad", "model": variant, "category": cat, "seed": seed,
                        "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                        "artifact_bytes": len(v_payload), "backbone_bytes": 52418000, **met,
                    })
                    del v_model, img_s, maps
                del mix_pools, fitted_xz, rep_scorers, cal_raw

            del baseline
            torch.cuda.empty_cache()

        save_json(dest_cat, cat_rows)
        all_rows.extend(cat_rows)
        ha_s = [r["small_aupro_05"] * 100 for r in cat_rows if r["model"] == "hybrid-agreement-compact"]
        md_s = [r["small_aupro_05"] * 100 for r in cat_rows if r["model"] == "mix-dino"]
        print(
            f"[mvtec_ad 5-seed] {cat:11s} | HAC SmallPRO@5={np.mean(ha_s):.2f}±{np.std(ha_s, ddof=1):.2f}% "
            f"| mix-dino SmallPRO@5={np.mean(md_s):.2f}±{np.std(md_s, ddof=1):.2f}%",
            flush=True,
        )
        del cal_feats, test_feats, evaluator
        torch.cuda.empty_cache()

    # Merge existing cg-mix-b+c+d 5-seed results cleanly
    cg_path = ROOT / "outputs" / "harmonized" / "mvtec_cgmix_10metrics.json"
    if cg_path.exists():
        for r in json.loads(cg_path.read_text(encoding="utf-8")):
            if r["model"] == "cg-mix-b+c+d" and r["category"] in cats:
                all_rows.append({**r, "dataset": "mvtec_ad"})
    save_json(OUT_DIR / "mvtec_hybrids_5seeds.json", all_rows)


def sample_pools_multiseed_fullframe(
    build_paths: list[Path],
    encoder: tuple,
    device: torch.device,
    seeds: tuple[int, ...],
) -> dict[int, dict[str, torch.Tensor]]:
    """Single pass over build_paths populating (8192, 32768, 16384, 16384) pools for all seeds."""
    limits = (8192, 32768, 16384, 16384)
    dims = {"fine": 512, "coarse": 512, "mid": 384, "deep": 384}
    ids_map: dict[tuple[int, str], np.ndarray] = {}
    pools: dict[int, dict[str, torch.Tensor]] = {s: {} for s in seeds}
    for s in seeds:
        for head, limit in zip(HEADS, limits, strict=True):
            rng = np.random.default_rng(s)
            total = len(build_paths) * (GRIDS[head] ** 2)
            idx_arr = np.sort(rng.choice(total, min(total, limit), replace=False))
            ids_map[(s, head)] = idx_arr
            pools[s][head] = torch.empty((len(idx_arr), dims[head]), device=device)

    def prepare(block):
        wrn, dino = zip(*(full_frame_views(p) for p in block), strict=True)
        return torch.stack(wrn), torch.stack(dino)

    wrn, dino = encoder
    offset = 0
    for low, high in ordered_prefetch(batches(build_paths, 6), prepare, workers=3):
        features = (*compact_wrn_embeddings(encode_tensors(low, wrn, device, True)), *encode_dino(high, dino, device))
        for head, values in zip(HEADS, features, strict=True):
            blk = GRIDS[head] ** 2
            start, end = offset * blk, (offset + len(low)) * blk
            for s in seeds:
                ids = ids_map[(s, head)]
                lo, hi = np.searchsorted(ids, (start, end))
                if hi > lo:
                    take = torch.as_tensor(ids[lo:hi] - start, device=device)
                    pools[s][head][lo:hi] = values.index_select(0, take)
        offset += len(low)
    return pools


def zip_payload(members):
    from optimize_banks import write_member
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, content, codec in members:
            write_member(archive, name, content, codec)
    return stream.getvalue()


def serialize_hybrid_fullframe(method: str, raw_banks: dict[str, bytes], calibration: dict | None, scorers: dict | None, *, compact: bool) -> bytes:
    from zipfile import ZIP_LZMA
    recipe = RECIPES[method]
    fit = moments(calibration, recipe, scorers) if calibration is not None else {}
    stats = BytesIO()
    np.savez_compressed(stats, **fit)
    members = []
    for head in recipe.heads:
        data = raw_banks[head]
        if compact:
            members.append((f"{head}.npz.xz", repack_npz(data), ZIP_STORED))
        elif head in ("mid", "deep"):
            members.append((f"{head}.bank", zip_payload([("bank.npz", data, ZIP_LZMA)]), ZIP_STORED))
        else:
            members.append((f"{head}.bank", data, ZIP_LZMA))
    members.extend((("normal.npz", stats.getvalue(), ZIP_STORED), ("recipe.json", json.dumps({"method": method, "preprocessing": "full-frame"}).encode(), ZIP_STORED)))
    return zip_payload(members)


def add_spatial_coarse(payload: bytes, coarse_cal_scores: torch.Tensor) -> bytes:
    center, scale = calibrate(coarse_cal_scores)
    stats = F.avg_pool2d(torch.stack((center, scale)).reshape(1, 2, 28, 28), 2, 2)[0]
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        fields = dict(archive)
    fields["cal_center"], fields["cal_scale"] = stats.cpu().numpy().astype(np.float16)
    buf = BytesIO()
    np.savez(buf, **fields)
    return buf.getvalue()


def run_fullframe_5seeds_dataset(dataset_name: str, cats: list[str], device: torch.device, encoder: tuple) -> None:
    per_cat_dir = OUT_DIR / f"{dataset_name}_per_cat"
    per_cat_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    head_kr = {h: (HEAD_SPECS[h].K, HEAD_SPECS[h].R) for h in HEADS}

    for cat in cats:
        dest_cat = per_cat_dir / f"{cat}.json"
        if dest_cat.exists():
            all_rows.extend(json.loads(dest_cat.read_text(encoding="utf-8")))
            continue

        split = (
            load_kolektor_split() if dataset_name == "kolektor_sdd2"
            else (load_btad_split(cat) if dataset_name == "btad" else load_visa_split(cat))
        )
        build_paths = split["splits"]["build"]["paths"]
        build_ids = split["splits"]["build"]["ids"]
        cal_paths = split["splits"]["calibration"]["paths"]
        test_paths = split["splits"]["test"]["paths"]
        n_cal = len(cal_paths)
        n_test = len(test_paths)

        evaluator = ExtendedLocalization(split["masks"]).on_device(device)
        cal_feats = extract_hybrid_test_features(cal_paths, encoder, device, full_frame_views)
        test_feats = extract_hybrid_test_features(test_paths, encoder, device, full_frame_views)
        pools_by_seed = sample_pools_multiseed_fullframe(build_paths, encoder, device, SEEDS)

        cat_rows = []
        for seed in SEEDS:
            pools_s = pools_by_seed[seed]
            raw_banks = {}
            for head, features in pools_s.items():
                wrn_flag = head in ("fine", "coarse")
                selected = coreset(features, min(len(features), 740 if wrn_flag else 1024), seed)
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

            # 1. hybrid-compact-mid
            hcm_payload = serialize_hybrid_fullframe("hybrid-compact-mid", raw_banks, cal_raw_base, base_scorers, compact=False)
            hcm_model = Predictor(hcm_payload, "hybrid-compact-mid", device)
            img_s, maps = score_hybrid_predictor(hcm_model, test_feats, device, n_test)
            met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
            cat_rows.append({
                "dataset": dataset_name, "model": "hybrid-compact-mid", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(hcm_payload), "backbone_bytes": 52418000, **met,
            })
            del hcm_model, img_s, maps

            # 2. hybrid-agreement-compact
            compact_payload = serialize_hybrid_fullframe("hybrid-agreement", raw_banks, cal_raw_base, base_scorers, compact=True)
            baseline = Predictor(compact_payload, "hybrid-agreement", device)
            img_s, maps = score_hybrid_predictor(baseline, test_feats, device, n_test)
            met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
            cat_rows.append({
                "dataset": dataset_name, "model": "hybrid-agreement-compact", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(compact_payload), "backbone_bytes": 52418000, **met,
            })
            del img_s, maps

            # 3. compact__fine-context
            fc_payload = package_trial(compact_payload, {}, {}, "fine-context")
            fc_model = TrialPredictor(fc_payload, device)
            img_s, maps = score_hybrid_predictor(fc_model, test_feats, device, n_test)
            met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
            cat_rows.append({
                "dataset": "visa" if dataset_name == "visa" else dataset_name,
                "model": "compact__fine-context", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(fc_payload), "backbone_bytes": 52418000, **met,
            })
            del fc_model, img_s, maps

            # 4 & 5. mix-dino & mix-all
            mix_pools = normal_pool_seeded(build_paths, encoder, device, seed, full_frame_views)
            fitted_xz, rep_scorers = replacement_heads_seeded(compact_payload, mix_pools, ["mix-dino", "mix-all"], device, seed)
            cal_raw = score_raw_split_feats(baseline, rep_scorers, cal_feats, device, n_cal)
            for variant in ("mix-dino", "mix-all"):
                overrides = ENSEMBLE_METHODS[variant]
                v_payload = assemble(compact_payload, fitted_xz, overrides, cal_raw, baseline, rep_scorers)
                v_model = Predictor(v_payload, "hybrid-agreement", device)
                img_s, maps = score_hybrid_predictor(v_model, test_feats, device, n_test)
                met = evaluate_predictions(split["labels"], split["masks"], img_s, maps, device, evaluator)
                cat_rows.append({
                    "dataset": dataset_name, "model": variant, "category": cat, "seed": seed,
                    "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                    "artifact_bytes": len(v_payload), "backbone_bytes": 52418000, **met,
                })
                del v_model, img_s, maps

            del baseline, base_scorers, cal_raw_base, mix_pools, fitted_xz, rep_scorers, cal_raw, raw_banks

            # 6. cg-mix-b+c+d
            cg_pools, _ = build_normal_pool(build_paths, build_ids, encoder, device, seed, preprocess=full_frame_views)
            scales = {h: compute_scale(cg_pools[h], HEAD_SPECS[h].unsigned) for h in HEADS}
            centroids_map = {h: fit_centroids(cg_pools[h], HEAD_SPECS[h].K, seed, ema=True) for h in HEADS}
            head_xz, head_raw_npz = {}, {}
            for h in HEADS:
                spec = HEAD_SPECS[h]
                K, R = head_kr[h]
                c_fp = centroids_map[h] if K > 0 else None
                sel_ids, _ = select_coreset(cg_pools[h], c_fp, R, seed, "B+C+D", scales[h], spec.unsigned, spec.metric)
                raw_npz, xz_bytes, _ = pack_head_bank(h, c_fp, cg_pools[h][sel_ids], scales[h], spec.unsigned, cal_feats[h], device)
                head_xz[h] = xz_bytes
                head_raw_npz[h] = raw_npz
            cg_payload, _ = assemble_zip_archive(head_xz, head_raw_npz, cal_feats, device)
            valid_loc = split.get("valid_loc_mask")
            if valid_loc is not None and not valid_loc.all():
                inner_ev = ExtendedLocalization(split["masks"][valid_loc]).on_device(device)
                mask_t = torch.as_tensor(valid_loc, device=device)
                class _MaskedEval:
                    def evaluate_device(self, maps_t):
                        return inner_ev.evaluate_device(maps_t[mask_t])
                cg_met, _, _, _ = cgmix_evaluate_predictor(cg_payload, cal_feats, test_feats, split["labels"], (224, 224), _MaskedEval(), device)
                del inner_ev, mask_t
            else:
                cg_met, _, _, _ = cgmix_evaluate_predictor(cg_payload, cal_feats, test_feats, split["labels"], (224, 224), evaluator, device)
            cat_rows.append({
                "dataset": dataset_name, "model": "cg-mix-b+c+d", "category": cat, "seed": seed,
                "manifest_sha256": split["manifest_sha256"], "test_images": n_test,
                "artifact_bytes": len(cg_payload), "backbone_bytes": 52418000, **cg_met,
            })
            del cg_pools, centroids_map, scales
            torch.cuda.empty_cache()

        save_json(dest_cat, cat_rows)
        all_rows.extend(cat_rows)
        ha_s = [r["small_aupro_05"] * 100 for r in cat_rows if r["model"] == "hybrid-agreement-compact"]
        cg_s = [r["small_aupro_05"] * 100 for r in cat_rows if r["model"] == "cg-mix-b+c+d"]
        print(
            f"[{dataset_name} 5-seed] {cat:11s} | HAC SmallPRO@5={np.mean(ha_s):.2f}±{np.std(ha_s, ddof=1):.2f}% "
            f"| CG-Mix SmallPRO@5={np.mean(cg_s):.2f}±{np.std(cg_s, ddof=1):.2f}%",
            flush=True,
        )
        del cal_feats, test_feats, pools_by_seed, evaluator
        torch.cuda.empty_cache()

    save_json(OUT_DIR / f"{dataset_name}_hybrids_5seeds.json", all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("mvtec_ad", "kolektor_sdd2", "visa", "btad"), default=["mvtec_ad", "kolektor_sdd2", "visa"])
    args = parser.parse_args()

    device = start_device()
    with torch.inference_mode():
        encoder = encoders("hybrid-agreement", device, ENCODERS_DIR, low_memory=True)
        for ds in args.datasets:
            if ds == "mvtec_ad":
                eval_mvtec_5seeds(device, encoder, list(CATEGORIES))
            elif ds == "kolektor_sdd2":
                run_fullframe_5seeds_dataset("kolektor_sdd2", ["kolektor"], device, encoder)
            elif ds == "visa":
                run_fullframe_5seeds_dataset("visa", list(VISA_CATEGORIES), device, encoder)
            elif ds == "btad":
                run_fullframe_5seeds_dataset("btad", list(BTAD_CATEGORIES), device, encoder)


if __name__ == "__main__":
    main()
