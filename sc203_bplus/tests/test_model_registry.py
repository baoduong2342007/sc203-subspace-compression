"""Tests for the SC203 3-tier model registry, alias resolution, warnings, and CSV coverage."""

from __future__ import annotations

import pathlib

import pytest

from sc203_bplus import model_registry as mr

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def test_registry_schema_and_required_fields() -> None:
    reg = mr.load_registry()
    errors = mr.validate_registry(reg)
    assert errors == [], f"Schema validation errors: {errors}"
    assert len(reg["models"]) >= 34
    for m in reg["models"]:
        assert m["faithfulness_notes"].strip()
        assert m["owner"].strip()
        assert m["backbone"].strip()


def test_registry_unique_ids_and_markdown_sync() -> None:
    reg = mr.load_registry()
    ids = [m["id"] for m in reg["models"]]
    cnames = [m["canonical_name"] for m in reg["models"]]
    assert len(ids) == len(set(ids))
    assert len(cnames) == len(set(cnames))

    md_text = (REPO_ROOT / "MODEL_REGISTRY.md").read_text(encoding="utf-8")
    missing = [c for c in cnames if c not in md_text]
    assert missing == [], f"Canonical names missing in MODEL_REGISTRY.md: {missing}"


@pytest.mark.parametrize(
    ("alias", "expected_id", "expected_subtier", "expected_badge", "expected_allowed"),
    [
        # Tier 1A CORE
        ("S2", "sc203_int4", "1A", "CORE", True),
        ("S2_gptq_int4", "sc203_int4", "1A", "CORE", True),
        ("SC203_S2_64", "sc203_int4", "1A", "CORE", True),
        ("H_lambda_1.0_S2", "sc203_int4", "1A", "CORE", True),
        ("B+", "sc203_int8", "1A", "CORE", True),
        ("SC203-BPlus-256KiB", "sc203_int8", "1A", "CORE", True),
        ("adaptive_int8_256k", "sc203_int8", "1A", "CORE", True),
        ("B0", "sc203_int8", "1A", "CORE", True),
        # Tier 1B ABLATION
        ("C0", "sc203_int4_rtn", "1B", "ABLATION", True),
        ("SC203 v3", "sc203_int4_rtn", "1B", "ABLATION", True),
        ("C1", "sc203_int4_leftrtn", "1B", "ABLATION", True),
        ("Raw4", "sc203_int4_raw", "1B", "ABLATION", True),
        ("S1_clip4", "sc203_int4_mseclip", "1B", "ABLATION", True),
        ("S2_weighted_minor_lw", "sc203_int4_weighted_lw", "1B", "ABLATION", True),
        ("single_784_S2", "sc203_single_scale", "1B", "ABLATION", True),
        ("top_left_dct_s1", "sc203_top_int4", "1B", "ABLATION", True),
        ("s14_S2_gptq4", "sc203_s14", "1B", "ABLATION", True),
        ("haar_left4", "sc203_internal_controls", "1B", "ABLATION", True),
        # Tier 1C MECHANISM
        ("S3_DPLO", "sc203_int4_dplo", "1C", "MECHANISM", "reference_only"),
        ("Projected_S2", "sc203_int4_proj", "1C", "MECHANISM", "reference_only"),
        ("CD_Surrogate", "sc203_int4_cdsur", "1C", "MECHANISM", "reference_only"),
        # Tier 2 TEAM-SEPARATE
        ("V14_final_w55_autohflip_256k", "sc203_trihybrid", "2A", "TEAM-SEPARATE", False),
        ("V7_dual_v3b59_896_w45_256k", "sc203_trihybrid", "2A", "TEAM-SEPARATE", False),
        ("baseline_package_v1", "sc203_companion_rtx5050", "2B", "TEAM-SEPARATE", "reference_only"),
        ("joint · 256 KiB", "sc203_gen0_alloc", "2C", "TEAM-SEPARATE", False),
        ("hybrid-agreement", "sc203_gen1_hybrid", "2C", "TEAM-SEPARATE", False),
        ("v2_nested256_fixed", "sc203_gen2_multiscale", "2C", "TEAM-SEPARATE", False),
        # Tier 3A EXT-FAIR
        ("top_fp16", "subspacead_fp16", "3A", "EXT-FAIR", True),
        ("top_int8", "top_pca_int8", "3A", "EXT-FAIR", True),
        ("rp_pca_tight_fp16", "rp_pca_fp16", "3A", "EXT-FAIR", True),
        ("full_mahalanobis_lw", "full_mahalanobis_lw", "3A", "EXT-FAIR", True),
        ("diag_lw", "diag_gaussian_lw", "3A", "EXT-FAIR", True),
        ("mean_only", "mean_only", "3A", "EXT-FAIR", True),
        ("coreset_pq_K16", "coreset_knn_pq", "3A", "EXT-FAIR", True),
        ("kmeans_knn", "kmeans_int8_1nn", "3A", "EXT-FAIR", True),
        # Tier 3B EXT-REF-ONLY
        ("PatchCore Original · Amazon FP32 10%", "upstream_patchcore", "3B", "EXT-REF-ONLY", "reference_only"),
        ("AnomalyDINO · Full-shot S/14", "upstream_anomalydino", "3B", "EXT-REF-ONLY", "reference_only"),
        # Tier 3C RED-FLAG
        ("Dinomaly", "redflag_dinomaly", "3C", "RED-FLAG", False),
        ("INP-Former", "redflag_inp_former", "3C", "RED-FLAG", False),
        ("RD4AD", "redflag_rd4ad", "3C", "RED-FLAG", False),
        ("SuperSimpleNet", "redflag_supersimplenet", "3C", "RED-FLAG", False),
        ("RAD-DINOv3", "redflag_rad_dinov3", "3C", "RED-FLAG", False),
    ],
)
def test_alias_resolution_across_all_tiers(
    alias: str,
    expected_id: str,
    expected_subtier: str,
    expected_badge: str,
    expected_allowed: object,
) -> None:
    entry = mr.resolve_alias(alias)
    assert entry is not None, f"Failed to resolve alias: {alias}"
    assert entry["id"] == expected_id
    assert entry["subtier"] == expected_subtier
    assert entry["status_badge"] == expected_badge
    assert type(entry["paper_allowed"]) is type(expected_allowed)
    assert entry["paper_allowed"] == expected_allowed


def test_repo_csv_coverage_zero_orphans() -> None:
    cov = mr.audit_repo_csv_coverage(REPO_ROOT)
    assert cov["csv_files_scanned"] >= 100
    assert cov["unique_identifiers"] >= 600
    assert cov["orphan_count"] == 0, f"Orphan CSV identifiers found: {cov['orphans']}"
    assert cov["ambiguous_count"] == 0, f"Ambiguous CSV identifiers found: {cov['ambiguous']}"


def test_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert mr.main(["--audit"]) == 0
    assert mr.main(["--lookup", "SC203_S2_64"]) == 0
    assert mr.main(["--warnings"]) == 0
    out = capsys.readouterr().out
    assert "SC203-INT4" in out
    assert "RED-FLAG" in out
    assert "SuperSimpleNet" in out
    assert mr.main(["--lookup", "__UNREGISTERED_MODEL_TOKEN__"]) == 1
