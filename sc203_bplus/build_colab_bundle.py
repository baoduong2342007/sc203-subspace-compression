"""Package sc203_bplus, tests, and the 30 locked MVTec/VisA/BTAD manifests into sc203_colab_bundle.zip (<1 MB)."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
TEAM = ROOT / "legacy_handoff"
OUT_ZIP = PKG_DIR / "sc203_colab_bundle.zip"


def build_bundle() -> Path:
    files: list[tuple[Path, str]] = []
    # Package sc203_bplus source, runners, and tests (exclude Colab notebooks/cells
    # and local-only/post-Stage-8C repo verification & audit helpers so default build
    # preserves the exact 57-file Stage 8C v7 Colab bundle file set).
    excluded_names = {
        "build_colab_bundle.py",
        "verify_repo_integrity.py",
        "audit_ad2_public_classf1.py",
    }
    for p in sorted(PKG_DIR.rglob("*.py")):
        if "__pycache__" in p.parts or "notebooks" in p.parts or p.name in excluded_names:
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

    with ZipFile(OUT_ZIP, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in files:
            zf.write(src, arcname=arc)

    digest = sha256(OUT_ZIP.read_bytes()).hexdigest()
    print(f"Built {OUT_ZIP.name}: {len(files)} files, {OUT_ZIP.stat().st_size / 1024:.1f} KiB, SHA-256={digest}")
    return OUT_ZIP


if __name__ == "__main__":
    build_bundle()
