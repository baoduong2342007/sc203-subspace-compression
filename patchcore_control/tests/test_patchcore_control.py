"""Tests for PatchCore provenance verification and cross-direction control benchmark."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CONTROL_DIR = Path(__file__).resolve().parent.parent
if str(CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROL_DIR))

import verify_patchcore_control as vpc  # noqa: E402


def test_repo1_allocation_provenance_and_repro() -> None:
    res = vpc.verify_repo1_allocation()
    assert res["status"] == "PASS"
    assert res["runs_verified"] == 9
    assert res["pretest_hashes_verified"] == 18
    assert res["metric_hashes_verified"] == 18
    assert set(res["manifest_sha256_matches"]) == {"bottle", "carpet", "hazelnut"}


def test_repo2_hybrid_aggregation_and_codec_parity() -> None:
    res = vpc.verify_repo2_hybrid()
    assert res["status"] == "PASS"
    assert res["configurations_verified"] == 271
    assert res["quality_rows_checked"] == 10553
    assert res["max_aggregation_diff"] < 1e-12
    assert res["manifest_sha256_verified_categories"] == 15
    assert res["release_manifest_banks"] == 15
    assert res["release_manifest_encoders"] == 2
    assert res["inference_verification_categories"] == 15
    parity = res["codec_and_scoring_parity"]
    assert parity["lossless_bit_exact"] is True
    assert parity["scoring_max_abs_diff"] < 1e-5


def test_generated_control_artifacts_exist_and_consistent() -> None:
    report = vpc.run_verification()
    assert report["status"] == "PASS"

    results_dir = CONTROL_DIR / "results"
    report_path = results_dir / "patchcore_verification_report.json"
    control_csv = results_dir / "patchcore_vs_sc203_mvtec15.csv"
    repro_csv = results_dir / "pilot_v2_allocation_repro.csv"

    assert report_path.is_file()
    assert control_csv.is_file()
    assert repro_csv.is_file()

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["status"] == "PASS"
    assert saved_report["control_benchmark_rows"] == 36

    with control_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 36
    configs = {r["config"] for r in rows}
    assert "PatchCore Original · Amazon FP32 10%" in configs
    assert "hybrid-agreement" in configs
    assert "SC203 B+ (B/14 · adaptive_int8_full)" in configs
    assert "SC203 v3 (B/14 · adaptive_int4_dct_full)" in configs

    with repro_csv.open("r", encoding="utf-8", newline="") as handle:
        repro_rows = list(csv.DictReader(handle))
    assert len(repro_rows) == 8
