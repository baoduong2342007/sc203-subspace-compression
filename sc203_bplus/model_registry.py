#!/usr/bin/env python3
"""Single-source-of-truth 3-tier model registry and provenance CLI for SC203.

Pure Python standard library (no torch/timm required) so provenance, alias
resolution, faithfulness warnings, and CSV coverage audits work anywhere.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_REGISTRY_PATH = pathlib.Path(__file__).resolve().parent / "model_registry.json"
DEFAULT_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

VALID_TIERS = {"tier1_main_paper", "tier2_team_other", "tier3_external_literature"}
VALID_SUBTIERS = {"1A", "1B", "1C", "2A", "2B", "2C", "3A", "3B", "3C"}
VALID_BADGES = {
    "CORE",
    "ABLATION",
    "MECHANISM",
    "TEAM-SEPARATE",
    "EXT-FAIR",
    "EXT-REF-ONLY",
    "RED-FLAG",
}
REQUIRED_MODEL_KEYS = {
    "id",
    "canonical_name",
    "tier",
    "subtier",
    "status_badge",
    "paper_allowed",
    "faithfulness_notes",
    "owner",
    "backbone",
    "legacy_aliases",
    "alias_patterns",
    "repo_paths",
    "drive_paths",
}
IDENTIFIER_COLUMNS: Tuple[str, ...] = (
    "arm",
    "tag",
    "ref_tag",
    "method",
    "Method",
    "Method (MVTec-15 only)",
    "method_name",
    "variant",
    "Variant",
    "model",
    "config",
)


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_registry(path: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """Load `sc203_bplus/model_registry.json`."""
    reg_path = pathlib.Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    with reg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _find_matching_models(name: str, registry: Dict[str, Any]) -> List[Dict[str, Any]]:
    query = name.strip()
    if not query:
        return []
    models = registry.get("models", [])

    # 1. Exact case-sensitive match on id, canonical_name, or legacy_aliases
    exact_cs: List[Dict[str, Any]] = []
    for m in models:
        candidates = [m.get("id", ""), m.get("canonical_name", "")] + list(m.get("legacy_aliases", []))
        if query in candidates:
            exact_cs.append(m)
    if exact_cs:
        return exact_cs

    # 2. Exact case-insensitive match on id, canonical_name, or legacy_aliases
    q_low = query.lower()
    exact_ci: List[Dict[str, Any]] = []
    for m in models:
        candidates = [m.get("id", ""), m.get("canonical_name", "")] + list(m.get("legacy_aliases", []))
        if any(c.lower() == q_low for c in candidates):
            exact_ci.append(m)
    if exact_ci:
        return exact_ci

    # 3. Regex fullmatch on alias_patterns
    pattern_matches: List[Dict[str, Any]] = []
    for m in models:
        for pat in m.get("alias_patterns", []):
            if re.fullmatch(pat, query):
                pattern_matches.append(m)
                break
    return pattern_matches


def resolve_alias(name: str, registry: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Resolve an experimental arm/tag/model name to its canonical registry entry."""
    reg = registry if registry is not None else load_registry()
    matches = _find_matching_models(name, reg)
    if not matches:
        return None
    if len(matches) > 1:
        ids = ", ".join(m["id"] for m in matches)
        raise ValueError(f"Ambiguous identifier {name!r} matched multiple models: {ids}")
    return matches[0]


def validate_registry(registry: Optional[Dict[str, Any]] = None) -> List[str]:
    """Validate schema integrity, uniqueness, regex syntax, and alias non-collision."""
    reg = registry if registry is not None else load_registry()
    errors: List[str] = []

    if not isinstance(reg, dict) or "models" not in reg:
        return ["Registry root must be an object containing 'models'."]

    models = reg.get("models", [])
    if not isinstance(models, list) or not models:
        return ["Registry 'models' must be a non-empty list."]

    seen_ids: Dict[str, int] = {}
    seen_canonical: Dict[str, int] = {}
    alias_owners: Dict[str, Set[str]] = defaultdict(set)

    for idx, m in enumerate(models):
        missing = sorted(REQUIRED_MODEL_KEYS - set(m.keys()))
        if missing:
            errors.append(f"Model[{idx}] missing keys: {missing}")
            continue

        mid = str(m["id"]).strip()
        cname = str(m["canonical_name"]).strip()
        if not mid:
            errors.append(f"Model[{idx}] has empty id")
        elif mid in seen_ids:
            errors.append(f"Duplicate model id: {mid!r}")
        seen_ids[mid] = idx

        if not cname:
            errors.append(f"Model {mid!r} has empty canonical_name")
        elif cname in seen_canonical:
            errors.append(f"Duplicate canonical_name: {cname!r}")
        seen_canonical[cname] = idx

        if m["tier"] not in VALID_TIERS:
            errors.append(f"Model {mid!r} has invalid tier: {m['tier']!r}")
        if m["subtier"] not in VALID_SUBTIERS:
            errors.append(f"Model {mid!r} has invalid subtier: {m['subtier']!r}")
        if m["status_badge"] not in VALID_BADGES:
            errors.append(f"Model {mid!r} has invalid status_badge: {m['status_badge']!r}")

        allowed = m["paper_allowed"]
        if allowed not in (True, False, "reference_only"):
            errors.append(f"Model {mid!r} has invalid paper_allowed: {allowed!r}")

        if not str(m["faithfulness_notes"]).strip():
            errors.append(f"Model {mid!r} has empty faithfulness_notes")

        for list_key in ("legacy_aliases", "alias_patterns", "repo_paths", "drive_paths"):
            if not isinstance(m[list_key], list):
                errors.append(f"Model {mid!r} field {list_key!r} must be a list")

        for alias in [mid, cname] + list(m["legacy_aliases"]):
            alias_str = str(alias).strip()
            if not alias_str:
                errors.append(f"Model {mid!r} contains empty alias")
            else:
                alias_owners[alias_str.lower()].add(mid)

        for pat in m["alias_patterns"]:
            try:
                re.compile(pat)
            except re.error as exc:
                errors.append(f"Model {mid!r} invalid regex {pat!r}: {exc}")

    for alias_low, owners in sorted(alias_owners.items()):
        if len(owners) > 1:
            errors.append(f"Alias collision for {alias_low!r}: owned by {sorted(owners)}")

    return errors


def _iter_active_csv_files(repo_root: pathlib.Path) -> List[pathlib.Path]:
    csv_files: List[pathlib.Path] = []
    bplus_res = repo_root / "sc203_bplus" / "results"
    if bplus_res.exists():
        csv_files.extend(p for p in bplus_res.rglob("*.csv") if p.name != "MANIFEST.csv")
    pc_res = repo_root / "patchcore_control" / "results"
    if pc_res.exists():
        csv_files.extend(pc_res.rglob("*.csv"))
    v34_dir = repo_root / "sc203_v3_v4_experiments"
    if v34_dir.exists():
        csv_files.extend(v34_dir.rglob("*.csv"))
    return sorted(csv_files)


def audit_repo_csv_coverage(
    repo_root: Optional[pathlib.Path] = None,
    registry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit identifier resolution coverage across all active CSV result files."""
    root = pathlib.Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    reg = registry if registry is not None else load_registry()

    csv_files = _iter_active_csv_files(root)
    token_sources: Dict[str, List[str]] = defaultdict(list)

    for csv_path in csv_files:
        rel = csv_path.relative_to(root).as_posix()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fns = reader.fieldnames or []
            cols = [c for c in fns if c in IDENTIFIER_COLUMNS]
            if not cols:
                continue
            seen_in_file: Set[str] = set()
            for row in reader:
                for col in cols:
                    val = (row.get(col) or "").strip()
                    if val and val not in seen_in_file:
                        seen_in_file.add(val)
                        token_sources[val].append(f"{rel}:{col}")

    resolved: Dict[str, str] = {}
    orphans: Dict[str, List[str]] = {}
    ambiguous: Dict[str, Dict[str, Any]] = {}

    for tok, srcs in sorted(token_sources.items()):
        matches = _find_matching_models(tok, reg)
        if not matches:
            orphans[tok] = srcs
        elif len(matches) > 1:
            ambiguous[tok] = {
                "matched_ids": [m["id"] for m in matches],
                "sources": srcs,
            }
        else:
            resolved[tok] = matches[0]["id"]

    return {
        "csv_files_scanned": len(csv_files),
        "unique_identifiers": len(token_sources),
        "resolved_count": len(resolved),
        "orphan_count": len(orphans),
        "ambiguous_count": len(ambiguous),
        "orphans": orphans,
        "ambiguous": ambiguous,
    }


def get_warning_models(registry: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return models carrying warning/caveat badges grouped in priority severity order."""
    reg = registry if registry is not None else load_registry()
    order = {"RED-FLAG": 0, "TEAM-SEPARATE": 1, "EXT-REF-ONLY": 2, "MECHANISM": 3, "EXT-FAIR": 4}
    flagged = [m for m in reg.get("models", []) if m.get("status_badge") in order]
    flagged.sort(key=lambda m: (order[m["status_badge"]], m["subtier"], m["canonical_name"]))
    return flagged


def _format_model_card(model: Dict[str, Any]) -> str:
    allowed_str = (
        "true (Main paper allowed)"
        if model["paper_allowed"] is True
        else ("reference_only (Reference / mechanism only)" if model["paper_allowed"] == "reference_only" else "false (DO NOT cite in main 1-backbone claims)")
    )
    lines = [
        f"Canonical Name : {model['canonical_name']}  [{model['status_badge']}]",
        f"ID             : {model['id']}",
        f"Tier / Subtier : {model['tier']} / {model['subtier']}",
        f"Owner          : {model['owner']}",
        f"Backbone       : {model['backbone']}",
        f"Paper Allowed  : {allowed_str}",
        f"Faithfulness   : {model['faithfulness_notes']}",
        f"Repo Paths     : {', '.join(model['repo_paths']) or '(none)'}",
        f"Drive Paths    : {', '.join(model['drive_paths']) or '(none)'}",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="SC203 3-Tier Model Registry lookup, CSV coverage audit, and warning inspector."
    )
    parser.add_argument("--lookup", type=str, help="Resolve an experimental arm/tag/model name.")
    parser.add_argument("--audit", action="store_true", help="Validate registry schema and audit CSV coverage.")
    parser.add_argument("--warnings", action="store_true", help="List all flagged models and faithfulness caveats.")
    parser.add_argument("--registry", type=pathlib.Path, default=None, help="Optional custom model_registry.json path.")
    args = parser.parse_args(argv)

    if not (args.lookup or args.audit or args.warnings):
        parser.print_help()
        return 0

    reg = load_registry(args.registry)
    exit_code = 0

    if args.lookup:
        try:
            entry = resolve_alias(args.lookup, reg)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if entry is None:
            print(f"NOT FOUND: {args.lookup!r} is not registered in model_registry.json", file=sys.stderr)
            return 1
        print(_format_model_card(entry))

    if args.audit:
        val_errs = validate_registry(reg)
        cov = audit_repo_csv_coverage(DEFAULT_REPO_ROOT, reg)
        print(f"Schema validation errors : {len(val_errs)}")
        for err in val_errs:
            print(f"  - {err}", file=sys.stderr)
        print(
            f"CSV coverage audit       : {cov['csv_files_scanned']} CSVs, "
            f"{cov['unique_identifiers']} unique identifiers, "
            f"{cov['resolved_count']} resolved, "
            f"{cov['orphan_count']} orphans, "
            f"{cov['ambiguous_count']} ambiguous"
        )
        for tok, srcs in cov["orphans"].items():
            print(f"  ORPHAN {tok!r} <- {srcs[:3]}", file=sys.stderr)
        for tok, info in cov["ambiguous"].items():
            print(f"  AMBIGUOUS {tok!r} -> {info['matched_ids']}", file=sys.stderr)
        if val_errs or cov["orphan_count"] > 0 or cov["ambiguous_count"] > 0:
            exit_code = 1

    if args.warnings:
        flagged = get_warning_models(reg)
        cur_badge = None
        for m in flagged:
            if m["status_badge"] != cur_badge:
                cur_badge = m["status_badge"]
                print(f"\n=== [{cur_badge}] ===")
            print(f"- {m['canonical_name']} ({m['subtier']}, allowed={m['paper_allowed']}): {m['faithfulness_notes']}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
