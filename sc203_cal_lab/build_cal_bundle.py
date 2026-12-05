"""Package isolated `sc203_cal_lab/` (code, unit tests, and 27 locked Dev manifests) into `sc203_cal_lab_bundle.zip`."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PKG_DIR = Path(__file__).resolve().parent
OUT_ZIP = PKG_DIR / "sc203_cal_lab_bundle.zip"


def build_bundle() -> Path:
    files: list[tuple[Path, str]] = []
    for p in sorted(PKG_DIR.rglob("*")):
        if p.is_dir():
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix in (".zip", ".pyc", ".pyo", ".ipynb"):
            continue
        if p.name == "build_cal_bundle.py":
            continue
        rel = p.relative_to(PKG_DIR.parent).as_posix()
        files.append((p, rel))

    with ZipFile(OUT_ZIP, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in files:
            zf.write(src, arcname=arc)

    digest = sha256(OUT_ZIP.read_bytes()).hexdigest()
    print(f"Built {OUT_ZIP.name}: {len(files)} files, {OUT_ZIP.stat().st_size / 1024:.1f} KiB, SHA-256={digest}")
    return OUT_ZIP


if __name__ == "__main__":
    build_bundle()
