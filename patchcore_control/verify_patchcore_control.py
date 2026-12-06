"""Independent CPU verification and cross-direction control benchmark for PatchCore vs SC203."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ALLOC_ROOT = ROOT / "legacy_handoff" / "test" / "patchcore-memory-allocation"
HYBRID_ROOT = ROOT / "legacy_handoff" / "test" / "patchcore-hybrid-agreement"
HYBRID_RESULTS_DIR = ROOT / "legacy_handoff" / "test" / "KET_QUA_CHAY" / "04_hybrid_reports_results"
MVTEC_CACHE_DIR = ROOT / "legacy_handoff" / "test" / "patchcore-compression" / "cache"
SC203_RESULTS_DIR = ROOT / "sc203_bplus" / "results"
OUT_DIR = Path(__file__).resolve().parent / "results"


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_close_tree(expected: Any, actual: Any, tol: float = 1e-12, ctx: str = "root") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise AssertionError(f"Dict mismatch at {ctx}: {set(expected)} vs {set(actual) if isinstance(actual, dict) else type(actual)}")
        for k in expected:
            _assert_close_tree(expected[k], actual[k], tol=tol, ctx=f"{ctx}.{k}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise AssertionError(f"List length mismatch at {ctx}: {len(expected)} vs {len(actual) if isinstance(actual, list) else type(actual)}")
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            _assert_close_tree(e, a, tol=tol, ctx=f"{ctx}[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if expected is None or actual is None:
            if expected is not actual:
                raise AssertionError(f"None mismatch at {ctx}: {expected} vs {actual}")
        elif not math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tol):
            raise AssertionError(f"Numeric mismatch at {ctx}: expected={expected}, actual={actual}, tol={tol}")
    else:
        if expected != actual:
            raise AssertionError(f"Value mismatch at {ctx}: {expected!r} vs {actual!r}")


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_repo1_allocation() -> dict[str, Any]:
    """Verify Repo 1 pre-test hashes, manifest alignment, and Pilot v2 study reproduction."""
    src_path = str(ALLOC_ROOT / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    from patchcore_budget.analysis import build_study_report  # noqa: PLC0415

    bundle_dir = ALLOC_ROOT / "results" / "pilot_v2_summary_20261105"
    runs = sorted((bundle_dir / "runs").glob("*/seed_*"))
    if len(runs) != 9:
        raise AssertionError(f"Expected 9 Pilot v2 runs, found {len(runs)}")

    pretest_verified = 0
    for run in runs:
        provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        for fname, field in (
            ("selected_configs.json", "selection_sha256_before_test"),
            ("candidate_manifest.json", "candidate_manifest_sha256_before_test"),
        ):
            if _sha256_bytes(run / fname) != provenance[field]:
                raise AssertionError(f"Pre-test hash mismatch: {run / fname}")
            pretest_verified += 1
        for fname, field in (
            ("config.json", "config_sha256_before_test"),
            ("candidates.csv", "candidates_sha256_before_test"),
        ):
            if field in provenance:
                if _sha256_bytes(run / fname) != provenance[field]:
                    raise AssertionError(f"Pre-test config/candidate hash mismatch: {run / fname}")
                pretest_verified += 1

    analysis_dir = bundle_dir / "analysis"
    analysis_inputs = json.loads((analysis_dir / "analysis_inputs.json").read_text(encoding="utf-8"))
    metric_hashes_verified = 0
    for record in analysis_inputs["inputs"]:
        category, seed = record["run"].replace("\\", "/").split("/")[-2:]
        run = bundle_dir / "runs" / category / seed
        for fname, field in (("metrics.json", "metrics_sha256"), ("candidate_metrics.json", "candidate_metrics_sha256")):
            if _sha256_bytes(run / fname) != record[field]:
                raise AssertionError(f"Metric hash mismatch: {run / fname}")
            metric_hashes_verified += 1

    manifest_matches = {}
    for mp in sorted((bundle_dir / "manifests").glob("*.json")):
        cache_mp = MVTEC_CACHE_DIR / mp.name
        if not cache_mp.is_file():
            raise AssertionError(f"Missing MVTec cache manifest: {cache_mp}")
        h_p1 = _sha256_bytes(mp)
        h_cache = _sha256_bytes(cache_mp)
        if h_p1 != h_cache:
            raise AssertionError(f"Manifest mismatch for {mp.name}: {h_p1} != {h_cache}")
        manifest_matches[mp.stem] = h_p1

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_out = Path(tmpdir) / "repro_analysis"
        build_study_report(runs, tmp_out)
        for name in (
            "paired_macro_summary.json",
            "paired_category_summary.json",
            "oracle_gaps.json",
            "alpha_macro_summary.json",
        ):
            expected = json.loads((analysis_dir / name).read_text(encoding="utf-8"))
            actual = json.loads((tmp_out / name).read_text(encoding="utf-8"))
            _assert_close_tree(expected, actual, tol=1e-12, ctx=name)

    cat_summary = json.loads((analysis_dir / "paired_category_summary.json").read_text(encoding="utf-8"))
    macro_summary = json.loads((analysis_dir / "paired_macro_summary.json").read_text(encoding="utf-8"))
    oracle_gaps = json.loads((analysis_dir / "oracle_gaps.json").read_text(encoding="utf-8"))

    repro_rows: list[dict[str, Any]] = []
    for row in cat_summary:
        if row["reference"] != "fixed":
            continue
        budget_kib = row["budget_bytes"] // 1024
        gaps = [
            g["regret"]
            for g in oracle_gaps
            if g["category"] == row["category"]
            and g["budget_bytes"] == row["budget_bytes"]
            and g["method"] == "joint"
            and g["metric"] == "aupro_0_3"
        ]
        repro_rows.append(
            {
                "scope": "category",
                "category": row["category"],
                "budget_kib": budget_kib,
                "reference": "fixed_d64",
                "seeds": row["seeds"],
                "aupro_0_3_delta_pp": round(100.0 * row["aupro_0_3_delta"], 6),
                "aupro_0_3_delta_seed_sd_pp": round(100.0 * row["aupro_0_3_delta_seed_sd"], 6),
                "image_auroc_delta_pp": round(100.0 * row["image_auroc_delta"], 6),
                "pixel_auroc_delta_pp": round(100.0 * row["pixel_auroc_delta"], 6),
                "joint_aupro_oracle_regret_pp": round(100.0 * statistics.mean(gaps), 6),
            }
        )
    for row in macro_summary:
        if row["reference"] != "fixed":
            continue
        budget_kib = row["budget_bytes"] // 1024
        gaps = [
            g["regret"]
            for g in oracle_gaps
            if g["budget_bytes"] == row["budget_bytes"]
            and g["method"] == "joint"
            and g["metric"] == "aupro_0_3"
        ]
        repro_rows.append(
            {
                "scope": "macro_3cat",
                "category": "equal_3cat_macro",
                "budget_kib": budget_kib,
                "reference": "fixed_d64",
                "seeds": "0,1,2",
                "aupro_0_3_delta_pp": round(100.0 * row["aupro_0_3_delta"], 6),
                "aupro_0_3_delta_seed_sd_pp": "",
                "image_auroc_delta_pp": round(100.0 * row["image_auroc_delta"], 6),
                "pixel_auroc_delta_pp": round(100.0 * row["pixel_auroc_delta"], 6),
                "joint_aupro_oracle_regret_pp": round(100.0 * statistics.mean(gaps), 6),
            }
        )

    return {
        "status": "PASS",
        "runs_verified": len(runs),
        "pretest_hashes_verified": pretest_verified,
        "metric_hashes_verified": metric_hashes_verified,
        "manifest_sha256_matches": manifest_matches,
        "reproduced_reports": [
            "paired_macro_summary.json",
            "paired_category_summary.json",
            "oracle_gaps.json",
            "alpha_macro_summary.json",
        ],
        "repro_rows": repro_rows,
    }


def _verify_codec_and_scoring_cpu() -> dict[str, Any]:
    core_dir = str(HYBRID_ROOT / "src" / "core")
    if core_dir not in sys.path:
        sys.path.insert(0, core_dir)
    from compression import Bank, fit_bank  # noqa: PLC0415
    from lossless_bank import transcode  # noqa: PLC0415

    gen = torch.Generator().manual_seed(0)
    pool = torch.rand((128, 64), generator=gen, dtype=torch.float32)
    order = list(range(len(pool)))
    budget = 4096

    signed_bank = fit_bank(pool, order, bits=4, budget=budget, unsigned=False)
    unsigned_bank = fit_bank(pool, order, bits=4, budget=budget, unsigned=True)
    signed_raw = signed_bank.serialize()
    unsigned_raw = unsigned_bank.serialize()
    if len(signed_raw) > budget or len(unsigned_raw) > budget:
        raise AssertionError(f"Budget exceeded: signed={len(signed_raw)}, unsigned={len(unsigned_raw)}")

    transcode_sizes: dict[str, int] = {}
    for codec in ("deflate-planes3", "lzma-planes3"):
        payload = transcode(signed_raw, codec)
        if len(payload) >= len(signed_raw):
            raise AssertionError(f"{codec} did not shrink raw NPZ: {len(payload)} >= {len(signed_raw)}")
        restored = Bank.deserialize(payload)
        if not np.array_equal(restored.bank, signed_bank.bank):
            raise AssertionError(f"Lossless roundtrip mismatch for {codec}")
        transcode_sizes[codec] = len(payload)

    queries = torch.rand((32, 64), generator=gen, dtype=torch.float32)
    score_decoded = signed_bank.score(queries)
    score_prepared = signed_bank.prepare(torch.device("cpu")).score(queries)
    max_score_diff = float((score_decoded - score_prepared).abs().max().item())
    if max_score_diff >= 1e-5:
        raise AssertionError(f"Bank.score vs PreparedBank.score parity failed: {max_score_diff}")

    return {
        "budget_bytes": budget,
        "signed_int4_raw_bytes": len(signed_raw),
        "unsigned_int4_raw_bytes": len(unsigned_raw),
        "transcoded_bytes": transcode_sizes,
        "lossless_bit_exact": True,
        "scoring_max_abs_diff": max_score_diff,
    }


def verify_repo2_hybrid() -> dict[str, Any]:
    """Verify Repo 2 CSV aggregation, shared manifest SHA-256s, release provenance, and codec parity."""
    cfgs = _load_csv(HYBRID_RESULTS_DIR / "all-configurations.csv")
    qual = _load_csv(HYBRID_RESULTS_DIR / "all-quality.csv")

    q_by_gc: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    q_hashes: dict[str, set[str]] = defaultdict(set)
    for row in qual:
        q_by_gc[(row["group"], row["config"])].append(row)
        if row["manifest_sha256"]:
            q_hashes[row["category"]].add(row["manifest_sha256"])

    quality_metrics = ("small_aupro_05", "aupro_05", "aupro_30", "image_auroc")
    max_agg_diff = 0.0
    verified_configs = 0
    for cfg in cfgs:
        key = (cfg["group"], cfg["config"])
        qrows = q_by_gc.get(key)
        if not qrows:
            raise AssertionError(f"Missing quality rows for {key}")
        by_seed: dict[str, list[dict[str, str]]] = defaultdict(list)
        for qr in qrows:
            by_seed[qr["seed"]].append(qr)
        complete_seeds = [s for s, grp in by_seed.items() if len(grp) == 15]
        if not complete_seeds:
            raise AssertionError(f"No complete 15-category seed for {key}")
        for metric in quality_metrics:
            per_seed_means = []
            for seed in complete_seeds:
                vals = [float(r[metric]) for r in by_seed[seed] if r[metric] != ""]
                if vals:
                    per_seed_means.append(statistics.mean(vals))
            if cfg[metric] != "" and per_seed_means:
                diff = abs(float(cfg[metric]) - statistics.mean(per_seed_means))
                max_agg_diff = max(max_agg_diff, diff)
                if diff >= 1e-12:
                    raise AssertionError(f"Aggregation mismatch at {key}.{metric}: diff={diff}")
        verified_configs += 1

    cache_hashes = {p.stem: _sha256_bytes(p) for p in sorted(MVTEC_CACHE_DIR.glob("*.json"))}
    if len(cache_hashes) != 15:
        raise AssertionError(f"Expected 15 MVTec cache manifests, found {len(cache_hashes)}")
    for cat, expected_sha in cache_hashes.items():
        if q_hashes.get(cat) != {expected_sha}:
            raise AssertionError(f"Manifest SHA-256 mismatch for {cat}: {q_hashes.get(cat)} != {expected_sha}")

    prov_dir = HYBRID_ROOT / "release_provenance"
    models_manifest = json.loads((prov_dir / "models_manifest.json").read_text(encoding="utf-8"))
    files = models_manifest["files"]
    bank_keys = [k for k in files if k.startswith("models/banks/") and k.endswith(".zip")]
    encoder_keys = [k for k in files if k.startswith("models/encoders/") and k.endswith(".safetensors")]
    if len(bank_keys) != 15 or len(encoder_keys) != 2 or "models/encoders/encoders.json" not in files:
        raise AssertionError(f"Unexpected release manifest entries: banks={len(bank_keys)}, encoders={len(encoder_keys)}")

    inf_verif = json.loads((HYBRID_ROOT / "reports" / "inference-verification.json").read_text(encoding="utf-8"))
    if len(inf_verif) != 15:
        raise AssertionError(f"Expected 15 inference verification records, found {len(inf_verif)}")
    for rec in inf_verif:
        if rec["shape"] != [224, 224] or not math.isfinite(float(rec["score"])):
            raise AssertionError(f"Invalid inference verification record: {rec}")

    codec_check = _verify_codec_and_scoring_cpu()

    return {
        "status": "PASS",
        "configurations_verified": verified_configs,
        "quality_rows_checked": len(qual),
        "max_aggregation_diff": max_agg_diff,
        "manifest_sha256_verified_categories": len(cache_hashes),
        "release_manifest_banks": len(bank_keys),
        "release_manifest_encoders": len(encoder_keys),
        "inference_verification_categories": len(inf_verif),
        "codec_and_scoring_parity": codec_check,
    }


def build_mvtec15_control_table() -> list[dict[str, Any]]:
    """Build matched 15-class MVTec AD control table comparing PatchCore track vs SC203 B+/v3."""
    cfgs = _load_csv(HYBRID_RESULTS_DIR / "all-configurations.csv")
    idx = {(r["group"], r["config"]): r for r in cfgs}

    pc10 = idx[("Đối chứng", "PatchCore Original · Amazon FP32 10%")]
    pc10_bytes = float(pc10["artifact_bytes"])
    pc10_pro5 = float(pc10["aupro_05"]) * 100.0
    pc10_sp5 = float(pc10["small_aupro_05"]) * 100.0

    hybrid_specs = [
        ("Upstream PatchCore", "Đối chứng", "PatchCore Original · Amazon FP32 10%", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "PatchCore Original · Amazon FP32 1%", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "Anomalib PatchCore 2.7.0", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "Lite PatchCore tác giả · Unified PCA32", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "Mahalanobis PatchCore tác giả · Streaming", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "SoftPatch tác giả · LOF, ảnh build sạch", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "Lightweight PatchCore tác giả · MobileNetV3-Small", "MobileNetV3-Small", "224"),
        ("Upstream Baseline", "Đối chứng", "AnomalyDINO · Full-shot S/14", "DINOv2-S/14", "392"),
        ("Upstream PatchCore", "Đối chứng", "ASO PatchCore · công thức bài báo", "WideResNet50-2 (L2+3)", "224"),
        ("Upstream PatchCore", "Đối chứng", "PatchCore-Lite · Product Quantization", "MobileNetV2 (MoViAD)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "raw · 256 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "fixed · 256 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "joint · 256 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "whitened_joint · 256 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "raw · 512 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "fixed · 512 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "joint · 512 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 1 Ext (Alloc v2)", "Allocation v2", "whitened_joint · 512 KiB", "ResNet18 (L2+3)", "224"),
        ("Repo 2 (WRN INT4)", "Nén bank", "int4-full · trần 512 KiB", "WideResNet50-2 (L2+3)", "224"),
        ("Repo 2 (WRN INT4)", "Nén bank", "int4-full · trần 1024 KiB", "WideResNet50-2 (L2+3)", "224"),
        ("Repo 2 (WRN INT4)", "INT4 Robust", "standard:11:0.0 · top-16", "WideResNet50-2 (L2)", "224"),
        ("Repo 2 (DINOv2 INT4)", "Hybrid DINOv2", "dino-two", "DINOv2-S/14", "392"),
        ("Repo 2 (Hybrid)", "Hybrid DINOv2", "hybrid-agreement", "WRN50-2 + DINOv2-S/14", "224 + 392"),
        ("Repo 2 (Hybrid)", "Hybrid DINOv2", "hybrid-compact-mid", "WRN50-2 + DINOv2-S/14", "224 + 392"),
        ("Repo 2 (Hybrid)", "Hybrid DINOv2", "hybrid-compact-deep", "WRN50-2 + DINOv2-S/14", "224 + 392"),
        ("Repo 2 (Hybrid)", "Hybrid DINOv2", "hybrid-wide", "WRN50-2 + DINOv2-S/14", "224 + 392"),
    ]

    rows: list[dict[str, Any]] = []
    for track, grp, cfg_name, backbone, res in hybrid_specs:
        r = idx[(grp, cfg_name)]
        art_bytes = float(r["artifact_bytes"])
        sp5 = float(r["small_aupro_05"]) * 100.0
        pro5 = float(r["aupro_05"]) * 100.0
        pro30 = float(r["aupro_30"]) * 100.0
        iauc = float(r["image_auroc"]) * 100.0
        rows.append(
            {
                "track": track,
                "source": f"all-configurations.csv [{grp}]",
                "config": cfg_name,
                "backbone": backbone,
                "resolution": res,
                "seeds": r["seeds"],
                "bank_kib": round(art_bytes / 1024.0, 2),
                "compression_vs_pc10_x": round(pc10_bytes / art_bytes, 2),
                "small_aupro_05_pct": round(sp5, 2),
                "aupro_05_pct": round(pro5, 2),
                "aupro_30_pct": round(pro30, 2),
                "image_auroc_pct": round(iauc, 2),
                "delta_pro5_vs_pc10_pp": round(pro5 - pc10_pro5, 2),
                "delta_sp5_vs_pc10_pp": round(sp5 - pc10_sp5, 2),
            }
        )

    def _add_sc203_rows(
        csv_name: str,
        key_col: str,
        tags: list[tuple[str, str, str]],
    ) -> None:
        raw_rows = [r for r in _load_csv(SC203_RESULTS_DIR / csv_name) if r.get("dataset") == "mvtec_ad"]
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in raw_rows:
            grouped[r[key_col]].append(r)
        for tag, display_name, backbone in tags:
            grp = grouped[tag]
            if len(grp) != 15:
                raise AssertionError(f"Expected 15 MVTec categories for {csv_name}:{tag}, got {len(grp)}")
            raw_kib = statistics.mean(float(x["raw_kib"]) for x in grp)
            pro5 = statistics.mean(float(x["aupro_05_pct"]) for x in grp)
            pro30 = statistics.mean(float(x["aupro_30_pct"]) for x in grp)
            iauc = statistics.mean(float(x["image_auroc_pct"]) for x in grp)
            has_sp5 = "small_aupro_05_pct" in grp[0] and grp[0]["small_aupro_05_pct"] != ""
            sp5 = statistics.mean(float(x["small_aupro_05_pct"]) for x in grp) if has_sp5 else None
            rows.append(
                {
                    "track": "SC203 Subspace (Post-5e811ba)",
                    "source": csv_name,
                    "config": display_name,
                    "backbone": backbone,
                    "resolution": "392 + 784",
                    "seeds": "det (N<=128)",
                    "bank_kib": round(raw_kib, 2),
                    "compression_vs_pc10_x": round((pc10_bytes / 1024.0) / raw_kib, 2),
                    "small_aupro_05_pct": round(sp5, 2) if sp5 is not None else "",
                    "aupro_05_pct": round(pro5, 2),
                    "aupro_30_pct": round(pro30, 2),
                    "image_auroc_pct": round(iauc, 2),
                    "delta_pro5_vs_pc10_pp": round(pro5 - pc10_pro5, 2),
                    "delta_sp5_vs_pc10_pp": round(sp5 - pc10_sp5, 2) if sp5 is not None else "",
                }
            )

    _add_sc203_rows(
        "stage3_s14.csv",
        "model",
        [
            ("adaptive_int8_full", "SC203 B+ (S/14 · adaptive_int8_full)", "DINOv2-S/14-reg4"),
            ("adaptive_int8_64k", "SC203 B+ (S/14 · adaptive_int8_64k)", "DINOv2-S/14-reg4"),
            ("adaptive_int4_dct_full", "SC203 v3 (S/14 · adaptive_int4_dct_full)", "DINOv2-S/14-reg4"),
        ],
    )
    _add_sc203_rows(
        "stage1_h1_h2.csv",
        "tag",
        [
            ("top_fp16_full", "SC203 B+ Ref (B/14 · top_fp16_full)", "DINOv2-B/14-reg4"),
            ("adaptive_int8_full", "SC203 B+ (B/14 · adaptive_int8_full)", "DINOv2-B/14-reg4"),
            ("adaptive_int8_256k", "SC203 B+ (B/14 · adaptive_int8_256k)", "DINOv2-B/14-reg4"),
            ("adaptive_int8_128k", "SC203 B+ (B/14 · adaptive_int8_128k)", "DINOv2-B/14-reg4"),
            ("adaptive_int8_64k", "SC203 B+ (B/14 · adaptive_int8_64k)", "DINOv2-B/14-reg4"),
        ],
    )
    _add_sc203_rows(
        "stage1_h4_codecs.csv",
        "tag",
        [
            ("adaptive_int4_dct_full", "SC203 v3 (B/14 · adaptive_int4_dct_full)", "DINOv2-B/14-reg4"),
            ("adaptive_int4_dct_64k", "SC203 v3 (B/14 · adaptive_int4_dct_64k)", "DINOv2-B/14-reg4"),
        ],
    )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_verification() -> dict[str, Any]:
    """Run Repo 1 & Repo 2 provenance audits, build control CSVs, and write the report JSON."""
    repo1 = verify_repo1_allocation()
    repo2 = verify_repo2_hybrid()
    control_rows = build_mvtec15_control_table()

    repro_csv = OUT_DIR / "pilot_v2_allocation_repro.csv"
    control_csv = OUT_DIR / "patchcore_vs_sc203_mvtec15.csv"
    report_json = OUT_DIR / "patchcore_verification_report.json"

    _write_csv(repro_csv, repo1["repro_rows"])
    _write_csv(control_csv, control_rows)

    repo1_summary = {k: v for k, v in repo1.items() if k != "repro_rows"}
    report = {
        "status": "PASS",
        "repo1_patchcore_memory_allocation": repo1_summary,
        "repo2_patchcore_hybrid_agreement": repo2,
        "control_benchmark_rows": len(control_rows),
        "input_checksums": {
            "all_configurations_csv": _sha256_bytes(HYBRID_RESULTS_DIR / "all-configurations.csv"),
            "all_quality_csv": _sha256_bytes(HYBRID_RESULTS_DIR / "all-quality.csv"),
            "models_manifest_json": _sha256_bytes(HYBRID_ROOT / "release_provenance" / "models_manifest.json"),
            "stage1_h1_h2_csv": _sha256_bytes(SC203_RESULTS_DIR / "stage1_h1_h2.csv"),
            "stage1_h4_codecs_csv": _sha256_bytes(SC203_RESULTS_DIR / "stage1_h4_codecs.csv"),
            "stage3_s14_csv": _sha256_bytes(SC203_RESULTS_DIR / "stage3_s14.csv"),
        },
        "output_checksums": {
            "pilot_v2_allocation_repro_csv": _sha256_bytes(repro_csv),
            "patchcore_vs_sc203_mvtec15_csv": _sha256_bytes(control_csv),
        },
    }
    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_verification()
    print(
        json.dumps(
            {
                "status": report["status"],
                "repo1_runs": report["repo1_patchcore_memory_allocation"]["runs_verified"],
                "repo2_configs": report["repo2_patchcore_hybrid_agreement"]["configurations_verified"],
                "control_rows": report["control_benchmark_rows"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
