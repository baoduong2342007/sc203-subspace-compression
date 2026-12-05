"""Build standalone Colab zip bundle `visa_v2_fg_lab_bundle.zip` inside `visa_v2_fg_lab/`."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build_bundle() -> Path:
    lab_dir = Path(__file__).resolve().parent
    out_zip = lab_dir / "visa_v2_fg_lab_bundle.zip"
    patterns = ["*.py", "*.md", "*.ipynb", "tests/*.py", "manifests/visa/*.json"]
    files = sorted({p for pat in patterns for p in lab_dir.glob(pat) if p.is_file() and p.name != out_zip.name})
    with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=f"visa_v2_fg_lab/{p.relative_to(lab_dir).as_posix()}")
    print(f"Built {out_zip} ({out_zip.stat().st_size / 1024:.1f} KiB, {len(files)} files)")
    return out_zip


if __name__ == "__main__":
    build_bundle()
