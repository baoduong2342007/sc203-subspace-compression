"""Step 1 verification: small-pool residual parity, monotonicity, tie-breaking, and Predictor round-trip."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from cg_mix import (
    HEAD_SPECS,
    HEADS,
    Predictor,
    assemble_zip_archive,
    build_normal_pool,
    compute_scale,
    extract_split_features,
    fit_centroids,
    pack_head_bank,
    pairwise_distance,
    quantize_decode,
    score_head_batched,
    select_coreset,
    start_device,
)
from advanced import DENSE, GRIDS, IMAGE, encoders
from compression import Bank
from experiment import Scorer
from patchcore_budget.datasets import load_manifest, resolve_dataset_path
from raw_scores import CosineBank

DATA_DIR = Path(__file__).resolve().parent / "data" / "mvtec_ad"
CACHE_DIR = Path(__file__).resolve().parent.parent / "patchcore-compression" / "cache"
ENCODERS_DIR = Path(__file__).resolve().parent.parent / "patchcore-hybrid-agreement" / "models" / "encoders"


def verify_selector_parity(pool: torch.Tensor, centroids_fp: torch.Tensor, R: int, seed: int, config: str, scale: torch.Tensor, unsigned: bool, metric: str):
    """Verify incremental min residual == direct recomputation, monotonicity, and R unique IDs."""
    chosen, trace = select_coreset(
        pool, centroids_fp, R, seed, config, scale, unsigned, metric, return_trace=True
    )
    assert len(chosen) == R, f"{config}: expected {R} IDs, got {len(chosen)}"
    assert len(set(chosen.tolist())) == R, f"{config}: duplicate IDs selected"

    use_q = config in ("B+D", "B+C+D")
    use_c = config in ("B+C", "B+C+D")
    query_space = pool.float() if metric == "euclidean" else F.normalize(pool.float(), dim=-1)

    residuals = trace["residuals"]
    prev_unselected = None
    prev_inc = None

    for step_idx, r_inc in enumerate(residuals):
        if use_c:
            k_selected = step_idx
            c_part = quantize_decode(centroids_fp, scale, unsigned) if use_q else centroids_fp.float()
            if k_selected > 0:
                p_raw = pool[chosen[:k_selected]]
                p_part = quantize_decode(p_raw, scale, unsigned) if use_q else p_raw.float()
                reps = torch.cat([c_part, p_part], dim=0)
            else:
                reps = c_part
            already = set(chosen[:k_selected].tolist())
        else:
            p_raw = pool[chosen[: step_idx + 1]]
            reps = quantize_decode(p_raw, scale, unsigned) if use_q else p_raw.float()
            already = set(chosen[: step_idx + 1].tolist())

        r_direct = pairwise_distance(query_space, reps, metric).amin(dim=1)
        mask_unselected = torch.ones(len(pool), dtype=torch.bool, device=pool.device)
        for idx in already:
            mask_unselected[idx] = False

        max_diff = (r_inc[mask_unselected] - r_direct[mask_unselected]).abs().max().item()
        assert max_diff < 1e-5, f"{config} step {step_idx}: direct vs min diff = {max_diff}"

        if prev_inc is not None:
            inc_r = (r_inc[mask_unselected] - prev_inc[mask_unselected]).max().item()
            assert inc_r <= 0.0, f"{config} step {step_idx}: incremental residual increased by {inc_r}"
        if prev_unselected is not None:
            inc = (r_direct[mask_unselected] - prev_unselected[mask_unselected]).max().item()
            assert inc <= 1e-5, f"{config} step {step_idx}: direct residual increased by {inc}"
        prev_unselected = r_direct
        prev_inc = r_inc


def verify_tie_breaking(device: torch.device):
    """Ensure exact distance ties deterministically choose the smallest pool ID."""
    # 6 orthogonal unit vectors in 8D; center at index 0 -> indices 1..5 all have exact equal distance
    pool = torch.eye(8, device=device, dtype=torch.float32)[:6]
    centroids_fp = pool[:1].clone()
    scale = torch.ones(8, device=device, dtype=torch.float32)
    for cfg in ("B+C", "B+C+D", "T"):
        chosen, _ = select_coreset(pool, centroids_fp, 3, seed=0, config=cfg, scale=scale, unsigned=True, metric="euclidean")
        assert chosen[:3].tolist() == [1, 2, 3], f"Tie break failed for {cfg}: got {chosen.tolist()}"


def main():
    device = start_device()
    print(f"Running Step 1 verification on {device} ({torch.cuda.get_device_name(0)})")

    # 1. Synthetic pool tests
    gen = torch.Generator(device=device).manual_seed(42)
    synth_euc = torch.rand((256, 64), device=device, generator=gen).clamp_min(0.0)
    synth_c_euc = torch.rand((16, 64), device=device, generator=gen).clamp_min(0.0)
    scale_euc = compute_scale(synth_euc, unsigned=True)

    synth_cos = F.normalize(torch.randn((256, 64), device=device, generator=gen), dim=-1)
    synth_c_cos = F.normalize(torch.randn((16, 64), device=device, generator=gen), dim=-1)
    scale_cos = compute_scale(synth_cos, unsigned=False)

    for cfg in ("B", "B+C", "B+D", "B+C+D"):
        verify_selector_parity(synth_euc, synth_c_euc, R=32, seed=0, config=cfg, scale=scale_euc, unsigned=True, metric="euclidean")
        verify_selector_parity(synth_cos, synth_c_cos, R=32, seed=0, config=cfg, scale=scale_cos, unsigned=False, metric="cosine")
    verify_tie_breaking(device)
    print("[PASS] Synthetic pool parity, monotonicity, and tie-breaking verified.")

    # 2. Real MVTec 'bottle' small pool + full pack/reload round-trip
    manifest = load_manifest(CACHE_DIR / "bottle.json")["records"]
    build_recs = [r for r in manifest if r["split"] == "build"]
    cal_recs = [r for r in manifest if r["split"] == "calibration"]
    test_recs = [r for r in manifest if r["split"] == "test"][:8]

    build_paths = [resolve_dataset_path(DATA_DIR, r["path"]) for r in build_recs]
    build_ids = [r["image_id"] for r in build_recs]
    cal_paths = [resolve_dataset_path(DATA_DIR, r["path"]) for r in cal_recs]
    test_paths = [resolve_dataset_path(DATA_DIR, r["path"]) for r in test_recs]

    with torch.inference_mode():
        encoder = encoders("hybrid-agreement", device, ENCODERS_DIR, low_memory=True)
        pools, pool_meta = build_normal_pool(build_paths, build_ids, encoder, device, seed=0)
        cal_feats = extract_split_features(cal_paths, encoder, device)
        test_feats = extract_split_features(test_paths, encoder, device)

        # Small-pool check on first 512 patches of all 4 heads
        for head in HEADS:
            spec = HEAD_SPECS[head]
            sub_pool = pools[head][:512]
            sub_scale = compute_scale(sub_pool, spec.unsigned)
            sub_centroids = fit_centroids(sub_pool, 16, seed=0, ema=True)
            for cfg in ("B", "B+C", "B+D", "B+C+D"):
                verify_selector_parity(
                    sub_pool, sub_centroids, R=32, seed=0, config=cfg,
                    scale=sub_scale, unsigned=spec.unsigned, metric=spec.metric
                )
        print("[PASS] MVTec bottle 4-head small-pool parity & monotonicity verified.")

        # Full bottle seed=0 B+C+D pack & reload round-trip check
        head_xz, head_raw_npz = {}, {}
        inmem_scorers = {}
        for head in HEADS:
            spec = HEAD_SPECS[head]
            pool = pools[head]
            scale = compute_scale(pool, spec.unsigned)
            centroids = fit_centroids(pool, spec.K, seed=0, ema=True)
            sel_ids, _ = select_coreset(pool, centroids, spec.R, seed=0, config="B+C+D",
                                        scale=scale, unsigned=spec.unsigned, metric=spec.metric)
            raw_npz, xz_bytes, dup_cnt = pack_head_bank(
                head, centroids, pool[sel_ids], scale, spec.unsigned, cal_feats[head], device
            )
            head_xz[head] = xz_bytes
            head_raw_npz[head] = raw_npz
            if head in ("fine", "coarse"):
                inmem_scorers[head] = Scorer(raw_npz, DENSE if head == "fine" else IMAGE, device, (spec.grid, spec.grid))
            else:
                inmem_scorers[head] = CosineBank(raw_npz, device, npz=True)
            # Verify channel-major LZMA unpacks identically
            with np.load(BytesIO(raw_npz), allow_pickle=False) as orig_arr:
                orig_bank = Bank.from_fields(orig_arr).bank
            import lzma
            with np.load(BytesIO(lzma.decompress(xz_bytes)), allow_pickle=False) as xz_arr:
                repacked_bank = Bank.from_fields(xz_arr).bank
            assert np.array_equal(orig_bank, repacked_bank), f"{head} LZMA repack mismatch!"

        archive_bytes, _ = assemble_zip_archive(head_xz, head_raw_npz, cal_feats, device)
        print(f"Packed bottle seed 0 B+C+D archive: {len(archive_bytes):,} bytes ({len(archive_bytes)/1024:.2f} KiB)")

        # Reload via Predictor and check exact match vs in-memory scorers
        model = Predictor(archive_bytes, "hybrid-agreement", device)
        raw_reloaded = {head: score_head_batched(model.scorers[head], head, test_feats[head], device) for head in HEADS}
        raw_inmem = {head: score_head_batched(inmem_scorers[head], head, test_feats[head], device) for head in HEADS}
        for head in HEADS:
            diff = (raw_reloaded[head] - raw_inmem[head]).abs().max().item()
            assert diff == 0.0, f"{head} reloaded raw score diff = {diff}"
        img_scores, maps = model.predict(raw_reloaded, (224, 224))
        assert torch.isfinite(img_scores).all() and torch.isfinite(maps).all(), "Non-finite predictions!"
        assert maps.shape == (len(test_paths), 224, 224), f"Unexpected map shape: {maps.shape}"
        print("[PASS] Full bottle pack/reload Predictor round-trip exact match verified.")


if __name__ == "__main__":
    from io import BytesIO
    main()
