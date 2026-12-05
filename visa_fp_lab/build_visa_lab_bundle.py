"""Build self-contained Colab zip bundle `visa_fp_lab_bundle.zip` inside `visa_fp_lab/`."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build_bundle() -> Path:
    lab_dir = Path(__file__).resolve().parent
    out_zip = lab_dir / "visa_fp_lab_bundle.zip"

    include_patterns = [
        "*.py",
        "*.md",
        "*.ipynb",
        "tests/*.py",
        "manifests/visa/*.json",
    ]
    files: list[Path] = []
    for pat in include_patterns:
        for p in sorted(lab_dir.glob(pat)):
            if p.is_file() and p.name != out_zip.name:
                files.append(p)

    # Deduplicate while preserving deterministic order
    unique_files = sorted(set(files))
    with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as zf:
        for p in unique_files:
            arcname = f"visa_fp_lab/{p.relative_to(lab_dir).as_posix()}"
            zf.write(p, arcname=arcname)
    print(f"Built {out_zip} ({out_zip.stat().st_size / 1024:.1f} KiB, {len(unique_files)} files)")
    return out_zip


if __name__ == "__main__":
    build_bundle()
