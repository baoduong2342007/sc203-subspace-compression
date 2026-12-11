#!/usr/bin/env python3
"""Unified repository integrity verifier for SC203 (main branch).

Verifies five acceptance gates and exits non-zero if any check fails:
1. Three official disjoint result MANIFESTs (Stage 0-6: 43, Stage 7: 15, Stage 8: 53 = 111 unique official payloads)
   plus the companion RTX 5050 replication MANIFEST (Baseline Package v1: 24 unique payloads):
   exact set equality against actual files on disk, byte sizes, SHA-256 digests, and unique drive_paths.
2. Independent provenance locks: Stage 4 lock manifest + 12/12 core source hashes, and
   Stage 7 lock_v2 dual SHA-256 (sidecar file digest + canonical JSON content digest).
3. Live numerical recomputation from raw CSV/JSON artifacts cross-checked directly against
   published text in README.md, sc203_bplus/README.md, STAGE8_PAPER_CLOSURE_REPORT.md,
   and AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md (plus absence of known stale/erroneous strings).
4. Zero broken internal Markdown links (relative paths and #heading anchors) across active docs.
5. Model Registry & 3-tier provenance coverage: valid schema, sync between model_registry.json and
   MODEL_REGISTRY.md, and zero orphan/ambiguous identifiers across all active result CSVs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import re
import sys
import unicodedata
from collections import defaultdict
from typing import Dict, List, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BPLUS_DIR = REPO_ROOT / "sc203_bplus"
RESULTS_DIR = BPLUS_DIR / "results"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha256(obj: dict, drop_key: str) -> str:
    clone = {k: v for k, v in obj.items() if k != drop_key}
    raw = json.dumps(clone, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(path: pathlib.Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def eq_macro(rows: List[Dict[str, str]], key_fn, col: str) -> Dict[object, float]:
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        val = r.get(col)
        if val in (None, "", "nan", "NaN"):
            continue
        fval = float(val)
        if not math.isnan(fval):
            buckets[key_fn(r)][r["dataset"]].append(fval)
    out = {}
    for k, dmap in buckets.items():
        mv = dmap.get("mvtec_ad", [])
        vi = dmap.get("visa", [])
        if mv and vi:
            out[k] = 0.5 * (sum(mv) / len(mv) + sum(vi) / len(vi))
        else:
            all_vals = [x for vs in dmap.values() for x in vs]
            if all_vals:
                out[k] = sum(all_vals) / len(all_vals)
    return out


def check_manifests(require_figures: bool) -> Tuple[List[str], Dict[str, int]]:
    errors: List[str] = []

    m06_path = RESULTS_DIR / "MANIFEST.csv"
    m07_path = RESULTS_DIR / "stage7_v3_optim" / "MANIFEST.csv"
    m08_path = RESULTS_DIR / "stage8_paper_closure" / "MANIFEST.csv"
    mbp_path = RESULTS_DIR / "baseline_package_v1" / "MANIFEST.csv"
    manifest_files = {m06_path.resolve(), m07_path.resolve(), m08_path.resolve(), mbp_path.resolve()}

    scopes = [
        ("Stage 0-6", m06_path, RESULTS_DIR, "local_path", 43, True, True),
        ("Stage 7", m07_path, RESULTS_DIR / "stage7_v3_optim", "rel_path", 15, True, True),
        ("Stage 8", m08_path, RESULTS_DIR / "stage8_paper_closure", "rel_path", 53, True, True),
        ("Baseline Pkg v1", mbp_path, RESULTS_DIR / "baseline_package_v1", "rel_path", 24, False, False),
    ]

    declared_resolved: Dict[pathlib.Path, str] = {}
    drive_paths: Dict[str, str] = {}
    drive_ids: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    official_declared = 0
    companion_declared = 0
    verified_on_disk = 0
    skipped_gitignored_figures = 0

    for label, mpath, base_dir, col_name, expected_n, is_official, require_drive_id in scopes:
        if not mpath.exists():
            errors.append(f"[{label}] Missing MANIFEST file: {mpath.relative_to(REPO_ROOT)}")
            continue
        rows = load_csv(mpath)
        counts[label] = len(rows)
        if len(rows) != expected_n:
            errors.append(f"[{label}] Expected {expected_n} rows in {mpath.name}, found {len(rows)}")

        seen_in_scope: Set[str] = set()
        for row in rows:
            rel = row[col_name].strip()
            if rel in seen_in_scope:
                errors.append(f"[{label}] Duplicate path inside manifest: {rel}")
                continue
            seen_in_scope.add(rel)

            full = (base_dir / rel).resolve()
            if full in manifest_files:
                errors.append(f"[{label}] Manifest self-reference is forbidden: {rel}")
            if full in declared_resolved:
                errors.append(
                    f"[{label}] Payload {rel} overlaps with another manifest ({declared_resolved[full]})"
                )
            declared_resolved[full] = f"{label}:{rel}"
            if is_official:
                official_declared += 1
            else:
                companion_declared += 1

            dpath = row.get("drive_path", "").strip()
            if not dpath:
                errors.append(f"[{label}] Missing drive_path for {rel}")
            else:
                if dpath in drive_paths:
                    errors.append(f"[{label}] Duplicate drive_path {dpath} (also in {drive_paths[dpath]})")
                drive_paths[dpath] = f"{label}:{rel}"

            did = row.get("drive_id", "").strip()
            if require_drive_id:
                if not did or did == "PENDING_DRIVE_SYNC":
                    errors.append(f"[{label}] Missing or pending drive_id for {rel}")
                else:
                    if did in drive_ids:
                        errors.append(f"[{label}] Duplicate drive_id {did} (also in {drive_ids[did]})")
                    drive_ids[did] = f"{label}:{rel}"
            elif did and did != "PENDING_DRIVE_SYNC":
                if did in drive_ids:
                    errors.append(f"[{label}] Duplicate drive_id {did} (also in {drive_ids[did]})")
                drive_ids[did] = f"{label}:{rel}"

            is_gitignored_figure = is_official and rel.startswith("figures/")
            if not full.exists():
                if is_gitignored_figure and not require_figures:
                    skipped_gitignored_figures += 1
                    continue
                errors.append(f"[{label}] Missing payload file on disk: {full.relative_to(REPO_ROOT)}")
                continue

            actual_size = full.stat().st_size
            expected_size = int(row["size_bytes"])
            if actual_size != expected_size:
                errors.append(f"[{label}] Size mismatch for {rel}: disk={actual_size} vs manifest={expected_size}")

            actual_sha = sha256_file(full)
            if actual_sha != row["sha256"].strip():
                errors.append(f"[{label}] SHA-256 mismatch for {rel}: disk={actual_sha[:12]} vs manifest={row['sha256'][:12]}")
            else:
                verified_on_disk += 1

    # Check actual files on disk under sc203_bplus/results
    # (excluding gitignored qualitative_maps, regenerable baseline_package_v1 figures, & MANIFEST.csv)
    actual_payloads: Set[pathlib.Path] = set()
    for p in RESULTS_DIR.rglob("*"):
        if not p.is_file():
            continue
        rel_res = p.relative_to(RESULTS_DIR).as_posix()
        if rel_res.startswith("qualitative_maps/"):
            continue
        if rel_res.startswith("baseline_package_v1/figures/") and p.suffix.lower() in {".png", ".pdf"}:
            continue
        if p.resolve() in manifest_files:
            continue
        actual_payloads.add(p.resolve())

    undeclared = sorted(p.relative_to(REPO_ROOT).as_posix() for p in actual_payloads - set(declared_resolved.keys()))
    if undeclared:
        errors.append(f"[MANIFEST] Undeclared payload files in sc203_bplus/results/: {undeclared}")

    counts["official_declared"] = official_declared
    counts["companion_declared"] = companion_declared
    counts["total_declared"] = len(declared_resolved)
    counts["verified_on_disk"] = verified_on_disk
    counts["skipped_gitignored_figures"] = skipped_gitignored_figures
    return errors, counts


def check_locks() -> List[str]:
    errors: List[str] = []

    # 1. Stage 4 lock manifest file SHA-256
    s4_lock_path = RESULTS_DIR / "stage4_lock_manifest.json"
    s7_lock_path = RESULTS_DIR / "stage7_v3_optim" / "stage7_lock_v2_manifest.json"
    s7_sha_path = RESULTS_DIR / "stage7_v3_optim" / "stage7_lock_v2_manifest.json.sha256"

    s7_lock = load_json(s7_lock_path)
    s4_ver = s7_lock["stage4_core_verification"]

    s4_actual_sha = sha256_file(s4_lock_path)
    if s4_actual_sha != s4_ver["lock_manifest_file_sha256"]:
        errors.append(
            f"[LOCK] stage4_lock_manifest.json SHA-256 mismatch: {s4_actual_sha} != {s4_ver['lock_manifest_file_sha256']}"
        )

    s4_lock = load_json(s4_lock_path)
    if s4_lock.get("lock_manifest_sha256") != s4_ver["lock_manifest_declared_sha256"]:
        errors.append("[LOCK] stage4_lock_manifest.json declared lock_manifest_sha256 mismatch")

    # Verify 12/12 core files from Stage 7 core_hashes
    core_hashes = s4_ver["core_hashes"]
    if len(core_hashes) != 12:
        errors.append(f"[LOCK] Expected 12 Stage 4 core files, found {len(core_hashes)}")
    for rel_src, expected_hash in core_hashes.items():
        src_path = BPLUS_DIR / rel_src
        if not src_path.exists():
            errors.append(f"[LOCK] Missing Stage 4 core source file: {rel_src}")
            continue
        actual_hash = sha256_file(src_path)
        if actual_hash != expected_hash:
            errors.append(f"[LOCK] Stage 4 core hash mismatch for {rel_src}: {actual_hash[:12]} != {expected_hash[:12]}")

    # 2. Stage 7 lock_v2 dual SHA-256
    sidecar_expected = s7_sha_path.read_text(encoding="utf-8").strip().split()[0]
    s7_file_sha = sha256_file(s7_lock_path)
    if s7_file_sha != sidecar_expected:
        errors.append(f"[LOCK] stage7_lock_v2_manifest.json sidecar SHA-256 mismatch: {s7_file_sha} != {sidecar_expected}")

    # Canonical JSON digest check (matching stage7_v3_optim.py format: json.dumps(..., indent=2, sort_keys=True))
    clone = {k: v for k, v in s7_lock.items() if k != "manifest_sha256"}
    canon_compact = hashlib.sha256(json.dumps(clone, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    canon_indent = hashlib.sha256(json.dumps(clone, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    declared_s7_sha = s7_lock["manifest_sha256"]
    if declared_s7_sha not in (canon_compact, canon_indent):
        errors.append(
            f"[LOCK] stage7_lock_v2_manifest.json canonical manifest_sha256 mismatch: declared={declared_s7_sha}"
        )

    return errors


def check_numbers_in_docs() -> Tuple[List[str], int]:
    errors: List[str] = []
    checks_run = 0

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    bplus_readme_txt = (BPLUS_DIR / "README.md").read_text(encoding="utf-8")
    s8_report_txt = (BPLUS_DIR / "docs" / "STAGE8_PAPER_CLOSURE_REPORT.md").read_text(encoding="utf-8")
    cf1_report_txt = (BPLUS_DIR / "docs" / "AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md").read_text(encoding="utf-8")
    pc_report_txt = (REPO_ROOT / "patchcore_control" / "PATCHCORE_CONTROL_REPORT.md").read_text(encoding="utf-8")

    def require_token(doc_name: str, doc_txt: str, token: str, reason: str):
        nonlocal checks_run
        checks_run += 1
        if token not in doc_txt:
            errors.append(f"[NUM] Missing '{token}' in {doc_name} ({reason})")

    def forbid_token(doc_name: str, doc_txt: str, token: str, reason: str):
        nonlocal checks_run
        checks_run += 1
        if token in doc_txt:
            errors.append(f"[NUM] Forbidden stale/erroneous token '{token}' found in {doc_name} ({reason})")

    # 1. Stage 1 raw CSV checks
    s1 = load_csv(RESULTS_DIR / "stage1_h1_h2.csv")
    s1_au = eq_macro(s1, lambda r: (r["group"], r["tag"]), "aupro_05_pct")
    s1_kb = eq_macro(s1, lambda r: (r["group"], r["tag"]), "raw_kib")
    require_token("README.md", readme_txt, f"{s1_au[('H1', 'top_fp16_full')]:.2f}%", "Stage 1 top_fp16_full")
    require_token("README.md", readme_txt, f"{s1_au[('H1', 'adaptive_int8_full')]:.2f}%", "Stage 1 B+ full")
    require_token("README.md", readme_txt, f"{s1_au[('H2_256k', 'adaptive_int8_256k')]:.2f}%", "Stage 1 B+@256k")
    require_token("README.md", readme_txt, f"{s1_kb[('H1', 'top_fp16_full')]:,.2f} KiB", "Stage 1 top_fp16 KiB")
    require_token("README.md", readme_txt, f"{s1_kb[('H1', 'adaptive_int8_full')]:,.2f} KiB", "Stage 1 B+ full KiB")

    # 2. Stage 7 Dev-27 raw CSV checks
    s7 = load_csv(RESULTS_DIR / "stage7_v3_optim" / "dev27" / "stage7_dev27_per_cat.csv")
    s7_au = eq_macro(s7, lambda r: (r["budget"], r["arm"]), "aupro_05_pct")
    require_token("README.md", readme_txt, f"{s7_au[('64k', 'S2')]:.2f}%", "Stage 7 S2@64k")
    require_token("README.md", readme_txt, f"{s7_au[('full', 'S2')]:.2f}%", "Stage 7 S2 full")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"{s7_au[('64k', 'S2')]:.3f}%", "Stage 7 S2@64k exact")

    # 3. Stage 8 Table 8 Dev-27 raw CSV checks (including binary MiB conversions!)
    s8 = load_csv(RESULTS_DIR / "stage8_paper_closure" / "session1_table8_dev27" / "stage8_table8_dev27.csv")
    s8_au = eq_macro(s8, lambda r: (r["budget"], r["arm"]), "aupro_05_pct")
    s8_ap = eq_macro(s8, lambda r: (r["budget"], r["arm"]), "pixel_ap_pct")
    s8_ia = eq_macro(s8, lambda r: (r["budget"], r["arm"]), "image_auroc_pct")
    s8_kb = eq_macro(s8, lambda r: (r["budget"], r["arm"]), "raw_kib")

    s2_64_au = f"{s8_au[('64k', 'S2_gptq_int4')]:.2f}%"
    s2_64_ap = f"{s8_ap[('64k', 'S2_gptq_int4')]:.2f}%"
    s2_64_ia = f"{s8_ia[('64k', 'S2_gptq_int4')]:.2f}%"
    mahal_kib = next(v for (b, a), v in s8_kb.items() if a == "full_mahalanobis_lw")
    mahal_mib = mahal_kib / 1024.0
    coreset_kib = next(v for (b, a), v in s8_kb.items() if a == "coreset_fp16")
    coreset_mib = coreset_kib / 1024.0

    for doc_n, doc_t in [("README.md", readme_txt), ("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt)]:
        require_token(doc_n, doc_t, s2_64_au, "Stage 8 S2@64k AUPRO")
        require_token(doc_n, doc_t, s2_64_ap, "Stage 8 S2@64k Pixel AP")
        require_token(doc_n, doc_t, s2_64_ia, "Stage 8 S2@64k I-AUROC")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"{mahal_kib:,.2f} KiB", "Full Mahal LW KiB")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"{mahal_mib:.2f} MiB", "Full Mahal LW binary MiB")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"{coreset_mib:.2f} MiB", "Coreset FP16 binary MiB")

    # 4. Stage 8C Tight RP-PCA Dev-27 checks
    s8c = load_csv(RESULTS_DIR / "stage8_paper_closure" / "session5_stage8c_patch" / "stage8c_dev27_rp_pca_tight.csv")
    s8c_au = eq_macro(s8c, lambda r: (r["budget"], r["arm"]), "aupro_05_pct")
    s8c_kb = eq_macro(s8c, lambda r: (r["budget"], r["arm"]), "raw_kib")
    s8c_boot = load_json(RESULTS_DIR / "stage8_paper_closure" / "session5_stage8c_patch" / "stage8c_dev27_rp_pca_bootstrap.json")
    b64 = next(x for x in s8c_boot if x["contrast"] == "S8C_64k_S2_vs_RPPCA_Tight")
    for doc_n, doc_t in [("README.md", readme_txt), ("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt)]:
        require_token(doc_n, doc_t, f"{s8c_au[('64k', 'rp_pca_tight_fp16')]:.2f}%", "Stage 8C RP-PCA Tight 64k AUPRO")
        require_token(doc_n, doc_t, f"{s8c_kb[('64k', 'rp_pca_tight_fp16')]:.2f} KiB", "Stage 8C RP-PCA Tight 64k KiB")
        require_token(doc_n, doc_t, f"+{b64['obs_delta_pp']:.3f} pp", "Stage 8C S2 vs RP-PCA Tight obs delta")
        require_token(doc_n, doc_t, f"+{b64['dev_equal_macro_mean_pp']:.3f} pp", "Stage 8C S2 vs RP-PCA Tight boot delta")

    # 5. Stage 8B DINOv2 block contrasts (obs & boot)
    blk = load_csv(
        RESULTS_DIR
        / "stage8_paper_closure"
        / "session2_cross_family_and_blocks"
        / "dino_blocks_dev27"
        / "stage8b_dino_blocks_dev27.csv"
    )
    blk_au = eq_macro(blk, lambda r: (r["block_group"], r["budget"], r["arm"]), "aupro_05_pct")
    blk_sum = load_json(
        RESULTS_DIR
        / "stage8_paper_closure"
        / "session2_cross_family_and_blocks"
        / "dino_blocks_dev27"
        / "stage8b_dino_blocks_summary.json"
    )
    mid_early_s2_obs = blk_au[("mid_5_8", "64k", "mid_5_8__S2_64k")] - blk_au[("early_1_4", "64k", "early_1_4__S2_64k")]
    mid_late_fp16_obs = blk_au[("mid_5_8", "full", "mid_5_8__top_fp16_full")] - blk_au[("late_8_11", "full", "late_8_11__top_fp16_full")]
    mid_late_fp16_boot = next(x for x in blk_sum["bootstrap"] if x["contrast"] == "BLK_mid_vs_late_FP16")["dev_equal_macro_mean_pp"]
    require_token("README.md", readme_txt, f"+{mid_early_s2_obs:.2f} pp", "Stage 8B mid-early S2@64k obs")
    require_token("README.md", readme_txt, f"+{mid_late_fp16_obs:.2f} pp", "Stage 8B mid-late FP16 obs")
    require_token("README.md", readme_txt, f"+{mid_late_fp16_boot:.2f} pp", "Stage 8B mid-late FP16 boot")

    # 6. Multi-SKU 5,000 SKU footprint
    msku = load_csv(
        RESULTS_DIR / "stage8_paper_closure" / "session4_mvtec_ff_viz_profile" / "stage8_multi_sku_footprint.csv"
    )
    row_5k = next(r for r in msku if int(r["n_skus"]) == 5000)
    fp16_5k = float(row_5k["top_fp16_full_total_mib"])
    s2_5k = float(row_5k["S2_64k_total_mib"])
    ratio_5k = fp16_5k / s2_5k
    for doc_n, doc_t in [("README.md", readme_txt), ("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt)]:
        require_token(doc_n, doc_t, f"{s2_5k:.2f} MiB", "5,000 SKU S2@64k MiB")
        require_token(doc_n, doc_t, f"{fp16_5k:,.2f} MiB", "5,000 SKU top_fp16 MiB")
        require_token(doc_n, doc_t, f"{ratio_5k:.2f}×", "5,000 SKU compression ratio")

    # 7. MVTec AD 2 Private Leaderboard & ClassF1 Audit
    b_lb = load_json(RESULTS_DIR / "stage4_ad2_private_leaderboard_bplus_256k.json")
    s_lb = load_json(
        RESULTS_DIR
        / "stage8_paper_closure"
        / "session3_blind_and_external"
        / "mvtec_ad2_private_s2"
        / "stage8_ad2_private_leaderboard_s2_64k.json"
    )
    cf1 = load_json(
        RESULTS_DIR
        / "stage8_paper_closure"
        / "session3_blind_and_external"
        / "mvtec_ad2_private_s2"
        / "ad2_public_classf1_audit.json"
    )
    for doc_n, doc_t in [("README.md", readme_txt), ("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt)]:
        require_token(doc_n, doc_t, f"{b_lb['overall_macro']['test_private']['aupro_05_pct']:.2f}%", "AD2 private B+ AUPRO")
        require_token(doc_n, doc_t, f"{b_lb['overall_macro']['test_private_mixed']['aupro_05_pct']:.2f}%", "AD2 private mixed B+ AUPRO")
        require_token(doc_n, doc_t, f"{s_lb['overall_macro']['test_private']['aupro_05_pct']:.2f}%", "AD2 private S2 AUPRO")
        require_token(doc_n, doc_t, f"{s_lb['overall_macro']['test_private_mixed']['aupro_05_pct']:.2f}%", "AD2 private mixed S2 AUPRO")
    require_token(
        "AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md",
        cf1_report_txt,
        f"{cf1['summary']['Bplus_256k']['mean_class_f1_pct']:.2f}%",
        "AD2 test_public B+ ClassF1",
    )
    require_token(
        "AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md",
        cf1_report_txt,
        f"{cf1['summary']['S2_64k']['mean_class_f1_pct']:.2f}%",
        "AD2 test_public S2 ClassF1",
    )

    # 8. Manifest counts & bundle reference in READMEs
    require_token("README.md", readme_txt, "111 artifact", "Unified 111 artifact count")
    require_token("README.md", readme_txt, "sc203_colab_bundle_stage8c_v7.zip", "Current Colab bundle name")
    require_token("sc203_bplus/README.md", bplus_readme_txt, "111 artifact", "sc203_bplus 111 artifact count")
    require_token("sc203_bplus/README.md", bplus_readme_txt, "verify_repo_integrity.py", "Integrity script listed")

    # 8b. Stage 8 mechanism, micro-controls, N_build & entropy precision checks from raw CSV
    mech = load_csv(RESULTS_DIR / "stage8_paper_closure" / "session2_s2_mechanism_dev27" / "stage8_s2_mechanism_dev27.csv")
    mech_au = eq_macro(mech, lambda r: (r["budget"], r["arm"]), "aupro_05_pct")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"| `raw_gptq` (GPTQ không xoay) | {mech_au[('64k', 'raw_gptq')]:.2f} |", "Stage 8 Table 3.2 raw_gptq AUPRO")

    mic = load_csv(RESULTS_DIR / "stage8_paper_closure" / "session2_s2_mechanism_dev27" / "stage8_micro_controls_dev27.csv")
    mic_au = eq_macro(mic, lambda r: (r["budget"], r["arm"]), "aupro_05_pct")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"0.5/0.5` (`{mic_au[('64k', 'S2_64k_gaussian_k3_s4_05_05')]:.2f}%`)", "Stage 8 micro-controls 0.5/0.5 AUPRO")

    ent = load_csv(RESULTS_DIR / "stage8_paper_closure" / "session2_s2_mechanism_dev27" / "stage8_entropy_coding_dev27.csv")
    ent_z = eq_macro(ent, lambda r: r["arm"], "zstd_bytes")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"`{ent_z['S2_full'] / 1024.0:.2f} KiB`", "Stage 8 S2_full zstd eq-macro KiB")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, f"`{ent_z['S2_64k'] / 1024.0:.2f} KiB`", "Stage 8 S2_64k zstd eq-macro KiB")

    # 9. Explicitly forbid known stale / erroneous strings in active top-level docs
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "1.16 MiB", "Decimal-divided MiB error for Full Mahal LW")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "47.5 MiB", "Decimal-divided MiB error for Coreset FP16")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "8.429.5 MiB", "Double-dot typo")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "1.701 KiB", "Ambiguous dot-thousands separator")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "1.157 KiB", "Ambiguous dot-thousands separator")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "1.838 KiB", "Ambiguous dot-thousands separator")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "1.763,8 KiB", "Mixed comma-decimal separator")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "10.000 lần", "Inconsistent dot-thousands separator")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "1.093 q25", "Inconsistent dot-thousands separator")
    forbid_token("AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md", cf1_report_txt, "1.084", "Inconsistent dot-thousands separator")
    forbid_token("AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md", cf1_report_txt, "42/42", "Stale Stage 0-6 manifest count (now 43/43)")
    require_token("AD2_CLASSF1_AUDIT_AND_CLEANUP_REPORT.md", cf1_report_txt, "43/43 MATCH", "Current Stage 0-6 manifest count")
    forbid_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "ở Mục 3.4", "Wrong section cross-ref for L4/CPU profiling (now Mục 3.5)")
    require_token("STAGE8_PAPER_CLOSURE_REPORT.md", s8_report_txt, "ở Mục 3.5", "Correct section cross-ref for L4/CPU profiling")
    forbid_token("PATCHCORE_CONTROL_REPORT.md", pc_report_txt, "42 SHA-256", "Stale Stage 0-6 SHA count")
    forbid_token("README.md", readme_txt, "sc203_colab_bundle_v6_stage6.zip", "Stale Stage 6 bundle claimed as current")

    return errors, checks_run


def github_slug(heading: str) -> str:
    # Strip markdown formatting (`code`, **bold**, *italic*, [text](url), $math$)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    text = text.replace("`", "").replace("*", "").replace("_", "").replace("$", "")
    text = unicodedata.normalize("NFC", text).strip().lower()
    out = []
    for ch in text:
        if ch.isalnum() or ch in (" ", "-"):
            out.append(ch)
    slug = "".join(out).replace(" ", "-")
    return slug


def extract_heading_slugs(md_path: pathlib.Path) -> Set[str]:
    slugs: Set[str] = set()
    counts: Dict[str, int] = defaultdict(int)
    in_code = False
    for line in md_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if m:
            base = github_slug(m.group(1))
            idx = counts[base]
            counts[base] += 1
            slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def check_markdown_links() -> Tuple[List[str], int, int]:
    errors: List[str] = []
    excluded_dirs = {".git", ".pytest_cache", ".venv", "venv", "build", "dist", "node_modules", "legacy_handoff", "part1_v3_cleanup"}
    md_files = sorted(
        p
        for p in REPO_ROOT.rglob("*.md")
        if not (excluded_dirs & set(p.parts))
    )
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    slug_cache: Dict[pathlib.Path, Set[str]] = {}
    checked_links = 0

    for md in md_files:
        txt = md.read_text(encoding="utf-8", errors="replace")
        in_code = False
        for lineno, line in enumerate(txt.splitlines(), 1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in link_re.finditer(line):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                if target.startswith("file://"):
                    checked_links += 1
                    errors.append(
                        f"[LINK] Forbidden local file:// link in {md.relative_to(REPO_ROOT).as_posix()}:{lineno} -> {target}"
                    )
                    continue
                checked_links += 1
                if "#" in target:
                    path_part, anchor = target.split("#", 1)
                else:
                    path_part, anchor = target, ""
                resolved = md if not path_part else (md.parent / path_part).resolve()
                if not resolved.exists():
                    errors.append(f"[LINK] Broken path in {md.relative_to(REPO_ROOT).as_posix()}:{lineno} -> {target}")
                    continue
                if anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
                    # Ignore GitHub line anchors (#L10-L20)
                    if re.match(r"^L\d+(-L\d+)?$", anchor):
                        continue
                    if resolved not in slug_cache:
                        slug_cache[resolved] = extract_heading_slugs(resolved)
                    if anchor.lower() not in slug_cache[resolved]:
                        errors.append(
                            f"[LINK] Broken anchor in {md.relative_to(REPO_ROOT).as_posix()}:{lineno} -> {target}"
                        )
    return errors, len(md_files), checked_links


def check_model_registry() -> Tuple[List[str], Dict[str, int]]:
    errors: List[str] = []
    stats: Dict[str, int] = {"models": 0, "csv_files": 0, "identifiers": 0, "orphans": 0}

    reg_json_path = BPLUS_DIR / "model_registry.json"
    reg_md_path = REPO_ROOT / "MODEL_REGISTRY.md"
    if not reg_json_path.exists():
        errors.append(f"[REGISTRY] Missing {reg_json_path.relative_to(REPO_ROOT).as_posix()}")
        return errors, stats
    if not reg_md_path.exists():
        errors.append(f"[REGISTRY] Missing {reg_md_path.relative_to(REPO_ROOT).as_posix()}")
        return errors, stats

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from sc203_bplus import model_registry as mr

    reg = mr.load_registry(reg_json_path)
    stats["models"] = len(reg.get("models", []))
    for verr in mr.validate_registry(reg):
        errors.append(f"[REGISTRY] Schema error: {verr}")

    cov = mr.audit_repo_csv_coverage(REPO_ROOT, reg)
    stats["csv_files"] = cov["csv_files_scanned"]
    stats["identifiers"] = cov["unique_identifiers"]
    stats["orphans"] = cov["orphan_count"]
    for tok, srcs in sorted(cov["orphans"].items()):
        errors.append(f"[REGISTRY] Orphan CSV identifier {tok!r} (e.g. {srcs[0]})")
    for tok, info in sorted(cov["ambiguous"].items()):
        errors.append(f"[REGISTRY] Ambiguous CSV identifier {tok!r} -> {info['matched_ids']}")

    md_txt = reg_md_path.read_text(encoding="utf-8")
    for m in reg.get("models", []):
        cname = m["canonical_name"]
        if cname not in md_txt:
            errors.append(f"[REGISTRY] Canonical model {cname!r} missing from MODEL_REGISTRY.md")

    return errors, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SC203 repository integrity (manifests, locks, numbers, links, registry).")
    parser.add_argument(
        "--require-figures",
        action="store_true",
        help="Fail if the 6 gitignored figures listed in Stage 0-6 MANIFEST.csv are not present locally.",
    )
    args = parser.parse_args()

    all_errors: List[str] = []

    m_errs, m_counts = check_manifests(require_figures=args.require_figures)
    all_errors.extend(m_errs)
    print(
        f"[1/5] MANIFESTs: Official (Stage 0-6={m_counts.get('Stage 0-6', 0)}, "
        f"Stage 7={m_counts.get('Stage 7', 0)}, Stage 8={m_counts.get('Stage 8', 0)} -> {m_counts.get('official_declared', 0)}) + "
        f"Companion (Baseline Pkg v1={m_counts.get('Baseline Pkg v1', 0)}) "
        f"(total unique={m_counts.get('total_declared', 0)}, verified on disk={m_counts.get('verified_on_disk', 0)}, "
        f"skipped gitignored figures={m_counts.get('skipped_gitignored_figures', 0)}) -> "
        f"{'PASS' if not m_errs else f'FAIL ({len(m_errs)})'}"
    )

    l_errs = check_locks()
    all_errors.extend(l_errs)
    print(f"[2/5] Provenance locks (Stage 4 12/12 core + Stage 7 lock_v2 dual SHA-256) -> {'PASS' if not l_errs else f'FAIL ({len(l_errs)})'}")

    n_errs, n_checks = check_numbers_in_docs()
    all_errors.extend(n_errs)
    print(f"[3/5] Raw CSV/JSON -> Published Docs numerical audit ({n_checks} assertions) -> {'PASS' if not n_errs else f'FAIL ({len(n_errs)})'}")

    k_errs, n_md, n_links = check_markdown_links()
    all_errors.extend(k_errs)
    print(f"[4/5] Internal Markdown links & anchors ({n_md} files, {n_links} links) -> {'PASS' if not k_errs else f'FAIL ({len(k_errs)})'}")

    r_errs, r_stats = check_model_registry()
    all_errors.extend(r_errs)
    print(
        f"[5/5] Model Registry & 3-Tier Provenance Coverage ({r_stats['models']} models, "
        f"{r_stats['csv_files']} CSVs, {r_stats['identifiers']} IDs, {r_stats['orphans']} orphans) -> "
        f"{'PASS' if not r_errs else f'FAIL ({len(r_errs)})'}"
    )

    if all_errors:
        print("\nFAILURES:", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("\nALL REPOSITORY INTEGRITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
