"""Package sc203_bplus, tests, and the 30 locked MVTec/VisA/BTAD manifests into sc203_colab_bundle.zip (<1 MB).

Line endings are made checkout-independent. The 12 locked core files are written in exactly the
byte variant (LF or CRLF) whose SHA-256 equals the hash recorded in
results/stage7_v3_optim/stage7_lock_v2_manifest.json (7 Stage-4-invariant files were locked as LF,
the 5 post-5e811ba files as CRLF); every other text member is written as LF. A Windows checkout
with `core.autocrlf=true` therefore produces a bundle that still passes the Colab core-hash guard.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
TEAM = ROOT / "legacy_handoff"
OUT_ZIP = PKG_DIR / "sc203_colab_bundle.zip"
TEXT_SUFFIXES = {".py", ".json"}
LOCK_MANIFEST = PKG_DIR / "results" / "stage7_v3_optim" / "stage7_lock_v2_manifest.json"
EXPECTED_LOCKED_CORE_COUNT = 12
COMMON_EXCLUDED_NAMES = {
    "build_colab_bundle.py",
    "verify_repo_integrity.py",
    "audit_ad2_public_classf1.py",
    "model_registry.py",
    "test_model_registry.py",
}
STAGE8_BASELINES_ONLY_RELPATHS = {
    "baselines/__init__.py",
    "baselines/stats.py",
    "baselines/tier0_tables_figs.py",
    "runners/stage8_baselines.py",
    "tests/test_stage8_baselines.py",
}
STAGE9_ONLY_RELPATHS = {
    "stage9_dplo.py",
    "runners/stage9_dplo_suite.py",
    "tests/test_stage9_dplo.py",
}


def _locked_core_hashes(lock_manifest: Path = LOCK_MANIFEST) -> dict[str, str]:
    if not lock_manifest.is_file():
        raise RuntimeError(f"Missing required Stage 7 lock manifest: {lock_manifest}")
    doc = json.loads(lock_manifest.read_text(encoding="utf-8"))
    raw = doc.get("stage4_core_verification", {}).get("core_hashes", {})
    if len(raw) != EXPECTED_LOCKED_CORE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_LOCKED_CORE_COUNT} locked core hashes in {lock_manifest}, found {len(raw)}"
        )
    return {f"sc203_bplus/{k}": v for k, v in raw.items()}


def _member_bytes(src: Path, arc: str, locked: dict[str, str]) -> bytes:
    data = src.read_bytes()
    if src.suffix not in TEXT_SUFFIXES:
        return data
    lf = data.replace(b"\r\n", b"\n")
    if arc in locked:
        for variant in (lf, lf.replace(b"\n", b"\r\n")):
            if sha256(variant).hexdigest() == locked[arc]:
                return variant
        raise RuntimeError(f"{arc}: neither LF nor CRLF bytes match the locked SHA-256 {locked[arc][:12]}...")
    return lf


def collect_bundle_files(profile: str = "stage8c") -> list[tuple[Path, str]]:
    if profile not in ("stage8c", "stage8-baselines", "stage9"):
        raise ValueError(f"Unsupported bundle profile: {profile}")

    files: list[tuple[Path, str]] = []
    # Default profile ("stage8c") preserves the exact 57-file Stage 8C v7 Colab bundle file set.
    # Profile "stage8-baselines" additionally includes the Stage 8 companion baseline package.
    # Profile "stage9" includes Stage 8C + baselines + Stage 9 S3/DPLO files.
    for p in sorted(PKG_DIR.rglob("*.py")):
        rel = p.relative_to(PKG_DIR)
        rel_parts = rel.parts
        rel_posix = rel.as_posix()
        if (
            "__pycache__" in rel_parts
            or "notebooks" in rel_parts
            or "results" in rel_parts
            or p.name in COMMON_EXCLUDED_NAMES
        ):
            continue
        if profile == "stage8c" and (
            rel_posix in STAGE8_BASELINES_ONLY_RELPATHS or rel_posix in STAGE9_ONLY_RELPATHS
        ):
            continue
        if profile == "stage8-baselines" and rel_posix in STAGE9_ONLY_RELPATHS:
            continue
        files.append((p, p.relative_to(ROOT).as_posix()))

    # Locked manifests: 15 MVTec AD + 12 VisA + 3 BTAD
    mvtec_dir = TEAM / "test" / "patchcore-compression" / "cache"
    for p in sorted(mvtec_dir.glob("*.json")):
        files.append((p, f"manifests/mvtec_ad/{p.name}"))

    visa_dir = TEAM / "test" / "sota-competitors-benchmark" / "data" / "visa" / "manifests"
    for p in sorted(visa_dir.glob("*.json")):
        files.append((p, f"manifests/visa/{p.name}"))

    btad_dir = TEAM / "test" / "sota-competitors-benchmark" / "data" / "btad" / "manifests"
    for p in sorted(btad_dir.glob("*.json")):
        if p.name == "manifest_summary.json":
            continue
        files.append((p, f"manifests/btad/{p.name}"))

    return files


def build_bundle(profile: str = "stage8c", out_zip: Path = OUT_ZIP) -> Path:
    files = collect_bundle_files(profile=profile)
    locked = _locked_core_hashes()
    with ZipFile(out_zip, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in files:
            info = ZipInfo.from_file(src, arcname=arc)
            info.compress_type = ZIP_DEFLATED
            zf.writestr(info, _member_bytes(src, arc, locked), compresslevel=9)
    missing = sorted(set(locked) - {arc for _, arc in files})
    if missing:
        raise RuntimeError(f"Locked core files missing from bundle: {missing}")

    digest = sha256(out_zip.read_bytes()).hexdigest()
    print(f"Built {out_zip.name} (profile={profile}): {len(files)} files, {out_zip.stat().st_size / 1024:.1f} KiB, SHA-256={digest}")
    return out_zip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build sc203_colab_bundle.zip with checkout-independent core hashes.")
    ap.add_argument(
        "--profile",
        choices=("stage8c", "stage8-baselines", "stage9"),
        default="stage8c",
        help="Bundle profile: 'stage8c' (default, exact 57-file Stage 8C v7 set), 'stage8-baselines', or 'stage9' (+Stage 9 DPLO).",
    )
    ap.add_argument("--out", type=Path, default=OUT_ZIP, help="Output zip path")
    args = ap.parse_args(argv)
    build_bundle(profile=args.profile, out_zip=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
