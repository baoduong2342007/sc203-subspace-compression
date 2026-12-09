"""Package sc203_bplus, tests, and the 30 locked MVTec/VisA/BTAD manifests into sc203_colab_bundle.zip (<1 MB).

Line endings are made checkout-independent. The 12 locked core files are written in exactly the
byte variant (LF or CRLF) whose SHA-256 equals the hash recorded in
results/stage7_v3_optim/stage7_lock_v2_manifest.json (7 Stage-4-invariant files were locked as LF,
the 5 post-5e811ba files as CRLF); every other text member is written as LF. A Windows checkout
with `core.autocrlf=true` therefore produces a bundle that still passes the Colab core-hash guard.
"""

from __future__ import annotations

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


def _locked_core_hashes() -> dict[str, str]:
    if not LOCK_MANIFEST.is_file():
        return {}
    doc = json.loads(LOCK_MANIFEST.read_text(encoding="utf-8"))
    return {f"sc203_bplus/{k}": v for k, v in doc["stage4_core_verification"]["core_hashes"].items()}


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


def build_bundle() -> Path:
    files: list[tuple[Path, str]] = []
    # Package sc203_bplus source, runners, baselines, and tests (exclude Colab notebooks/cells)
    for p in sorted(PKG_DIR.rglob("*.py")):
        rel_parts = p.relative_to(PKG_DIR).parts
        if "__pycache__" in rel_parts or "notebooks" in rel_parts or "results" in rel_parts or p.name == "build_colab_bundle.py":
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

    locked = _locked_core_hashes()
    with ZipFile(OUT_ZIP, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in files:
            info = ZipInfo.from_file(src, arcname=arc)
            info.compress_type = ZIP_DEFLATED
            zf.writestr(info, _member_bytes(src, arc, locked), compresslevel=9)
    missing = sorted(set(locked) - {arc for _, arc in files})
    if missing:
        raise RuntimeError(f"Locked core files missing from bundle: {missing}")

    digest = sha256(OUT_ZIP.read_bytes()).hexdigest()
    print(f"Built {OUT_ZIP.name}: {len(files)} files, {OUT_ZIP.stat().st_size / 1024:.1f} KiB, SHA-256={digest}")
    return OUT_ZIP


if __name__ == "__main__":
    build_bundle()
