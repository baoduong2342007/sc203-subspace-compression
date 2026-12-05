"""Pre-Lock Audit Runner: Fixed Multi-Zone Bootstrap Re-Audit + Dev-Only Matched blocks 5..9 Control.

Run this BEFORE signing the Stage 4 SHA-256 lock:
  1. Preserves original `stage1_bootstrap_verdicts.json` as `stage1_bootstrap_verdicts_v1_old.json`.
  2. Re-runs all 11 original Stage 1 contrasts + missing `H2_128k_adaptive_int8_vs_top_int8` on cached
     `maps_cache` using the fixed multi-zone `metrics.py` evaluator (no tail truncation).
  3. Optionally (`--run-b59-dev`) performs 1 single-pass extraction (`max_block=9`) on Dev MVTec+VisA to:
     (a) produce the matched 4-codec `blocks 5..9` control table (`full-rank` + `256 KiB`), and
     (b) compute paired 10,000-resample bootstrap CIs for `H4_64k_dct_int4_vs_adaptive_int8` and
         `H4_64k_dct_int4_vs_raw_int4` on `blocks 5..8`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from sc203_bplus.checkpointing import AtomicDriveCheckpoint
from sc203_bplus.datasets_extra import (
    DATASET_SOURCES,
    load_locked_manifest_split,
    validate_npz_mask_geometry,
)
from sc203_bplus.features import extract_single_pass_features, load_dinov2_encoder
from sc203_bplus.metrics import ExtendedLocalization, evaluate_predictions, paired_image_bootstrap
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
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


def _verdict_050(low: float, high: float) -> str:
    if low > 0.50:
        return "WIN (> +0.50 pp)"
    if high < -0.50:
        return "LOSS (< -0.50 pp)"
    if low >= -0.50 and high <= 0.50:
        return "EQUIVALENT (within +-0.50 pp)"
    return "INCONCLUSIVE"


def _load_exact_csv_macro_map(drive_out: Path) -> dict[str, tuple[float, float, float]]:
    """Map tag -> (mvtec_mean, visa_mean, dev_macro) from Stage 1 CSVs."""
    by_tag_ds: dict[tuple[str, str], list[float]] = {}
    for fn in ("stage1_h1_h2.csv", "stage1_h4_codecs.csv"):
        p = drive_out / fn
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tag = row["tag"]
                ds = row["dataset"]
                by_tag_ds.setdefault((tag, ds), []).append(float(row["aupro_05_pct"]))
    out: dict[str, tuple[float, float, float]] = {}
    tags = {t for t, _ in by_tag_ds}
    for t in tags:
        mv = float(np.mean(by_tag_ds[(t, "mvtec_ad")])) if (t, "mvtec_ad") in by_tag_ds else float("nan")
        vi = float(np.mean(by_tag_ds[(t, "visa")])) if (t, "visa") in by_tag_ds else float("nan")
        out[t] = (mv, vi, 0.5 * (mv + vi))
    return out


def _run_bootstrap_pair(
    pair_name: str,
    key_a: str,
    key_b: str,
    maps_cache_dir: Path,
    *,
    extra_maps_dir: Path | None = None,
    n_resamples: int = 10_000,
    exact_delta_pp: float | None = None,
) -> dict:
    ds_boots = {}
    for ds in ("mvtec_ad", "visa"):
        items = []
        for cat in DATASET_SOURCES[ds]["categories"]:
            main_p = maps_cache_dir / f"{ds}__{cat}_maps.npz"
            extra_p = (extra_maps_dir / f"{ds}__{cat}_extra64.npz") if extra_maps_dir is not None else None
            with np.load(main_p, allow_pickle=False) as z_main:
                validate_npz_mask_geometry(z_main, ds, main_p)
                masks = z_main["masks"].astype(bool)
                maps_a = z_main[key_a].astype(np.float32) if key_a in z_main else None
                maps_b = z_main[key_b].astype(np.float32) if key_b in z_main else None
                valid_loc = z_main["valid_loc"].astype(bool) if "valid_loc" in z_main else None
                labels_z = z_main["labels"].astype(np.int64) if "labels" in z_main else None
            if (maps_a is None or maps_b is None) and extra_p is not None and extra_p.is_file():
                with np.load(extra_p, allow_pickle=False) as z_ext:
                    if maps_a is None and key_a in z_ext:
                        maps_a = z_ext[key_a].astype(np.float32)
                    if maps_b is None and key_b in z_ext:
                        maps_b = z_ext[key_b].astype(np.float32)
            if maps_a is None or maps_b is None:
                raise KeyError(f"Missing map key(s) for {pair_name} ({key_a}, {key_b}) in {ds}/{cat}")
            item = {"category": cat, "masks": masks, "maps_a": maps_a, "maps_b": maps_b}
            if valid_loc is not None:
                item["valid_loc"] = valid_loc
            elif labels_z is not None:
                item["labels"] = labels_z
            items.append(item)
        ds_boots[ds] = paired_image_bootstrap(items, n_resamples=n_resamples, fpr_cap=0.05, seed=0)

    dev_samples = 0.5 * (ds_boots["mvtec_ad"]["macro_samples_pp"] + ds_boots["visa"]["macro_samples_pp"])
    dev_low = float(np.percentile(dev_samples, 2.5))
    dev_high = float(np.percentile(dev_samples, 97.5))
    dev_mean = float(np.mean(dev_samples))

    return {
        "pair": pair_name,
        "key_a": key_a,
        "key_b": key_b,
        "exact_csv_delta_pp": exact_delta_pp,
        "dev_delta_pp": dev_mean,
        "dev_ci95_low_pp": dev_low,
        "dev_ci95_high_pp": dev_high,
        "verdict_050pp": _verdict_050(dev_low, dev_high),
        "mvtec_delta_pp": ds_boots["mvtec_ad"]["macro_delta_mean_pp"],
        "mvtec_ci95": [ds_boots["mvtec_ad"]["macro_ci95_low_pp"], ds_boots["mvtec_ad"]["macro_ci95_high_pp"]],
        "visa_delta_pp": ds_boots["visa"]["macro_delta_mean_pp"],
        "visa_ci95": [ds_boots["visa"]["macro_ci95_low_pp"], ds_boots["visa"]["macro_ci95_high_pp"]],
    }


def run_dev_b59_control_and_64k_maps(
    drive_out: Path,
    datasets_dir: Path,
    manifests_dir: Path,
    extra_maps_dir: Path,
) -> list[dict]:
    """Single-pass extraction on Dev MVTec+VisA (max_block=9) for matched blocks 5..9 table + 64k maps."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = load_dinov2_encoder("b14", device, max_block=9)
    ckpt = AtomicDriveCheckpoint(drive_out / "checkpoints")
    extra_maps_dir.mkdir(parents=True, exist_ok=True)

    b59_specs = [
        ("b59_top_fp16_full", SubspaceCodecConfig("top", "fp16")),
        ("b59_top_int8_full", SubspaceCodecConfig("top", "int8")),
        ("b59_adaptive_int8_full", SubspaceCodecConfig("adaptive", "int8")),
        ("b59_adaptive_int4_raw_full", SubspaceCodecConfig("adaptive", "int4_raw")),
        ("b59_adaptive_int4_dct_full", SubspaceCodecConfig("adaptive", "int4_dct")),
        ("b59_top_int8_256k", SubspaceCodecConfig("top", "int8", budget_bytes=256 * 1024)),
        ("b59_adaptive_int8_256k", SubspaceCodecConfig("adaptive", "int8", budget_bytes=256 * 1024)),
        ("b59_adaptive_int4_dct_256k", SubspaceCodecConfig("adaptive", "int4_dct", budget_bytes=256 * 1024)),
    ]

    all_rows: list[dict] = []
    for ds in ("mvtec_ad", "visa"):
        pp = DATASET_SOURCES[ds]["preprocessing"]
        for cat in DATASET_SOURCES[ds]["categories"]:
            uid = f"stage2_b59_control/{ds}__{cat}"
            kspec = {"ds": ds, "cat": cat, "v": 1}
            if pp != "full-frame":
                kspec["mask_preprocessing"] = pp
            extra_p = extra_maps_dir / f"{ds}__{cat}_extra64.npz"
            cached = ckpt.load(uid, kspec)
            if cached is not None and extra_p.is_file():
                all_rows.extend(cached)
                continue

            print(f"  [B59+64k] {ds}/{cat}...", flush=True)
            sp = load_locked_manifest_split(manifests_dir / ds / f"{cat}.json", datasets_dir / ds, preprocessing=pp)
            tmp_mm = Path("/content/tmp_b59_mm") / f"{ds}__{cat}"
            if tmp_mm.exists():
                shutil.rmtree(tmp_mm, ignore_errors=True)
            bf = extract_single_pass_features(sp["splits"]["build"]["paths"], encoder, device, pp, batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm / "build")
            tf = extract_single_pass_features(sp["splits"]["test"]["paths"], encoder, device, pp, batch_size=4, include_v1_v2=True, memmap_dir=tmp_mm / "test")
            vloc = sp["valid_loc"]
            ev = ExtendedLocalization(sp["masks"][vloc] if not vloc.all() else sp["masks"]).on_device(device)

            # (a) Matched blocks 5..9 control (4 codecs, head-free, blur k=3 sigma=4.0)
            sps_59 = [fit_pca_spectrum(bf["v2_392"], device=device), fit_pca_spectrum(bf["v2_784"], device=device)]
            cat_rows: list[dict] = []
            for tag, cfg in b59_specs:
                enc = encode_class_bank(sps_59, cfg)
                ld = load_class_bank(enc["payload"], device, true_bases=enc["true_bases"])
                sc, mp = score_multiscale_bank([tf["v2_392"], tf["v2_784"]], ld, device)
                met = evaluate_predictions(sp["labels"], sp["masks"], sc, mp, device, evaluator=ev)
                sin_vals = [d["sin_theta_max"] for d in ld["diagnostics"] if d["sin_theta_max"] is not None]
                cat_rows.append(dict(
                    dataset=ds, category=cat, tag=tag, blocks="5..9",
                    side_mode=cfg.side_mode, codec=cfg.codec,
                    budget_kib=(cfg.budget_bytes // 1024) if cfg.budget_bytes is not None else -1,
                    raw_kib=enc["raw_bytes"] / 1024.0, basis_kib=enc["basis_only_bytes"] / 1024.0,
                    sin_theta_max=max(sin_vals) if sin_vals else None,
                    aupro_05_pct=100.0 * met["aupro_05"], pixel_ap_pct=100.0 * met["pixel_ap"],
                    image_auroc_pct=100.0 * met["image_auroc"],
                ))

            # (b) Cache 64 KiB INT4 maps on blocks 5..8 so paired bootstrap for H4_64k can run cleanly
            sps_58 = [fit_pca_spectrum(bf["sub_392"], device=device), fit_pca_spectrum(bf["sub_784"], device=device)]
            extra_maps = {}
            for codec in ("int4_raw", "int4_dct"):
                cfg64 = SubspaceCodecConfig("adaptive", codec, budget_bytes=64 * 1024)
                enc64 = encode_class_bank(sps_58, cfg64)
                ld64 = load_class_bank(enc64["payload"], device, compute_diagnostics=False)
                _, mp64 = score_multiscale_bank([tf["sub_392"], tf["sub_784"]], ld64, device)
                extra_maps[f"h4_64__adaptive_{codec}"] = mp64.detach().cpu().numpy().astype(np.float16)
            np.savez_compressed(extra_p, **extra_maps)

            ckpt.save(uid, kspec, cat_rows)
            all_rows.extend(cat_rows)
            del bf, tf, ev
            shutil.rmtree(tmp_mm, ignore_errors=True)
            torch.cuda.empty_cache()
            gc.collect()

    _write_csv(drive_out / "stage2_dev_blocks5to9_matched.csv", all_rows)
    return all_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--run-b59-dev", action="store_true", help="Also run Dev-only matched blocks 5..9 table + 64k bootstrap maps")
    args = ap.parse_args()

    drive_out = args.drive_out
    maps_cache = drive_out / "maps_cache"
    extra_maps_dir = drive_out / "maps_cache_64k"

    # Preserve original Stage 1 bootstrap artifact untouched
    old_json = drive_out / "stage1_bootstrap_verdicts.json"
    old_backup = drive_out / "stage1_bootstrap_verdicts_v1_old.json"
    old_by_pair: dict[str, dict] = {}
    if old_json.is_file():
        if not old_backup.is_file():
            shutil.copy2(old_json, old_backup)
        for item in json.loads(old_backup.read_text(encoding="utf-8")):
            old_by_pair[item["pair"]] = item

    b59_rows: list[dict] = []
    if args.run_b59_dev:
        print("=== Running Dev-Only Matched blocks 5..9 Control + 64 KiB Bootstrap Maps ===", flush=True)
        b59_rows = run_dev_b59_control_and_64k_maps(drive_out, args.datasets_dir, args.manifests_dir, extra_maps_dir)
    elif (drive_out / "stage2_dev_blocks5to9_matched.csv").is_file():
        print(
            "[WARNING] --run-b59-dev was not passed; existing stage2_dev_blocks5to9_matched.csv was NOT refreshed "
            "and may reflect pre-fix MVTec masks.",
            flush=True,
        )

    exact_map = _load_exact_csv_macro_map(drive_out)

    # (pair_name, map_key_a, map_key_b, csv_tag_a, csv_tag_b)
    pairs = [
        ("H1_adaptive_int8_vs_top_int8_full", "h1__adaptive_int8", "h1__top_int8", "adaptive_int8_full", "top_int8_full"),
        ("H1_adaptive_int8_vs_top_fp16_full", "h1__adaptive_int8", "h1__top_fp16", "adaptive_int8_full", "top_fp16_full"),
        ("H4_dct_int4_vs_top_fp16_full", "h4__adaptive_int4_dct_full", "h1__top_fp16", "adaptive_int4_dct_full", "top_fp16_full"),
        ("H4_dct_int4_vs_raw_int4_full", "h4__adaptive_int4_dct_full", "h4__adaptive_int4_raw_full", "adaptive_int4_dct_full", "adaptive_int4_raw_full"),
        ("H4_dct_int4_vs_adaptive_int8_full", "h4__adaptive_int4_dct_full", "h1__adaptive_int8", "adaptive_int4_dct_full", "adaptive_int8_full"),
        ("H2_256k_adaptive_int8_vs_top_int8", "h2_256__adaptive_int8", "h2_256__top_int8", "adaptive_int8_256k", "top_int8_256k"),
        ("H2_128k_adaptive_int8_vs_top_int8", "h2_128__adaptive_int8", "h2_128__top_int8", "adaptive_int8_128k", "top_int8_128k"),
        ("H2_64k_adaptive_int8_vs_top_int8", "h2_64__adaptive_int8", "h2_64__top_int8", "adaptive_int8_64k", "top_int8_64k"),
        ("H2_512k_adaptive_int8_vs_top_int8", "h2_512__adaptive_int8", "h2_512__top_int8", "adaptive_int8_512k", "top_int8_512k"),
        ("H4_128k_dct_int4_vs_top_int8", "h4_128__adaptive_int4_dct", "h2_128__top_int8", "adaptive_int4_dct_128k", "top_int8_128k"),
        ("H4_128k_dct_int4_vs_raw_int4", "h4_128__adaptive_int4_dct", "h4_128__adaptive_int4_raw", "adaptive_int4_dct_128k", "adaptive_int4_raw_128k"),
        ("H4_256k_dct_int4_vs_top_int8", "h4_256__adaptive_int4_dct", "h2_256__top_int8", "adaptive_int4_dct_256k", "top_int8_256k"),
    ]
    if extra_maps_dir.is_dir() and any(extra_maps_dir.glob("*_extra64.npz")):
        pairs.extend([
            ("H4_64k_dct_int4_vs_adaptive_int8", "h4_64__adaptive_int4_dct", "h2_64__adaptive_int8", "adaptive_int4_dct_64k", "adaptive_int8_64k"),
            ("H4_64k_dct_int4_vs_raw_int4", "h4_64__adaptive_int4_dct", "h4_64__adaptive_int4_raw", "adaptive_int4_dct_64k", "adaptive_int4_raw_64k"),
        ])

    print(f"\n=== Re-Auditing {len(pairs)} Stage 1 Contrasts ({args.bootstrap:,} resamples, fixed multi-zone grid) ===", flush=True)
    new_verdicts: list[dict] = []
    for pname, ka, kb, ta, tb in pairs:
        ex_d = (exact_map[ta][2] - exact_map[tb][2]) if (ta in exact_map and tb in exact_map) else None
        v = _run_bootstrap_pair(
            pname, ka, kb, maps_cache,
            extra_maps_dir=extra_maps_dir if extra_maps_dir.is_dir() else None,
            n_resamples=args.bootstrap,
            exact_delta_pp=ex_d,
        )
        old_v = old_by_pair.get(pname)
        v["old_ci95_pp"] = [old_v["dev_ci95_low_pp"], old_v["dev_ci95_high_pp"]] if old_v else None
        v["old_verdict_050pp"] = old_v["verdict_050pp"] if old_v else None
        new_verdicts.append(v)

    (drive_out / "stage1_bootstrap_verdicts_v2_fixed.json").write_text(
        json.dumps(new_verdicts, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# STAGE 1 BOOTSTRAP RE-AUDIT (Fixed Multi-Zone Quantile Evaluator & Aligned MVTec Mask Geometry vs Old Backup)",
        "",
        "> Reason for re-audit: (1) original `_fast_aupro_curve_per_image` stopped at `fpr_cap * 1.15` (5.75% FPR), causing tail truncation on skewed resamples; fixed evaluator covers `[0, 15%]` densely, `[15%, 40%]` at medium density, and down to `min(score)` (`fpr=1.0`); (2) `mvtec_ad` masks now match `center-crop` (`8/7x -> crop`) image geometry with `valid_loc` empty-mask filtering. `Old CI95` / `Old Verdict` come from `stage1_bootstrap_verdicts_v1_old.json` (pre-fix backup).",
        "",
        "| Contrast | Exact CSV Δ (pp) | Old CI95 (pp) | New Boot Δ (pp) | New CI95 (pp) | Old Verdict | **New Verdict** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for v in new_verdicts:
        ex_s = f"{v['exact_csv_delta_pp']:+.3f}" if v["exact_csv_delta_pp"] is not None else "—"
        old_ci = f"[{v['old_ci95_pp'][0]:+.3f}, {v['old_ci95_pp'][1]:+.3f}]" if v["old_ci95_pp"] else "*(new)*"
        old_vd = v["old_verdict_050pp"] or "*(new)*"
        lines.append(
            f"| `{v['pair']}` | {ex_s} | {old_ci} | {v['dev_delta_pp']:+.3f} "
            f"| [{v['dev_ci95_low_pp']:+.3f}, {v['dev_ci95_high_pp']:+.3f}] | {old_vd} | **{v['verdict_050pp']}** |"
        )

    if b59_rows:
        lines.extend([
            "",
            "## Dev-Only Matched `blocks 5..9` Control Table (Zero Confounder, Head-Free)",
            "| Variant | Raw KiB (Mean) | `sin(theta_max)` | MVTec AUPRO@5 | VisA AUPRO@5 | **Dev Macro** | Dev I-AUROC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for tag in list(dict.fromkeys(r["tag"] for r in b59_rows)):
            mv = [r for r in b59_rows if r["tag"] == tag and r["dataset"] == "mvtec_ad"]
            vi = [r for r in b59_rows if r["tag"] == tag and r["dataset"] == "visa"]
            rk = 0.5 * (np.mean([r["raw_kib"] for r in mv]) + np.mean([r["raw_kib"] for r in vi]))
            sn = 0.5 * (np.mean([r["sin_theta_max"] for r in mv]) + np.mean([r["sin_theta_max"] for r in vi]))
            a_mv, a_vi = float(np.mean([r["aupro_05_pct"] for r in mv])), float(np.mean([r["aupro_05_pct"] for r in vi]))
            i_dev = 0.5 * (float(np.mean([r["image_auroc_pct"] for r in mv])) + float(np.mean([r["image_auroc_pct"] for r in vi])))
            lines.append(f"| `{tag}` | {rk:.1f} | {sn:.4f} | {a_mv:.2f}% | {a_vi:.2f}% | **{0.5*(a_mv+a_vi):.2f}%** | {i_dev:.2f}% |")

    report = "\n".join(lines) + "\n"
    (drive_out / "STAGE1_BOOTSTRAP_REAUDIT.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
