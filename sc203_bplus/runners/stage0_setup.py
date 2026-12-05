"""Stage 0 — Colab L4 verification, pytest sanity check, Dev dataset downloads (MVTec AD + VisA), and protocol lock."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

from sc203_bplus import PROTOCOL_VERSION
from sc203_bplus.datasets_extra import DATASET_SOURCES, ensure_dataset, load_locked_manifest_split


def hash_source_tree(pkg_dir: Path) -> dict[str, str]:
    hashes = {}
    for p in sorted(pkg_dir.rglob("*.py")):
        rel = p.relative_to(pkg_dir).as_posix()
        hashes[rel] = sha256(p.read_bytes()).hexdigest()
    return hashes


def run_stage0(work_dir: Path, drive_out: Path, datasets_dir: Path, manifests_dir: Path) -> dict:
    drive_out.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Stage 0.1] Hardware & Environment Check ===", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required! Please switch Colab runtime to L4 GPU.")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({vram_gib:.1f} GiB VRAM) | PyTorch: {torch.__version__}", flush=True)

    print("\n=== [Stage 0.2] Running Unit Tests (pytest) ===", flush=True)
    test_file = work_dir / "tests" / "test_sc203_bplus.py"
    subprocess.run([sys.executable, "-m", "pytest", "-v", str(test_file)], check=True)

    print("\n=== [Stage 0.3] Downloading & Extracting Dev Datasets (MVTec AD + VisA) ===", flush=True)
    mvtec_dir = ensure_dataset("mvtec_ad", datasets_dir, delete_archive=True)
    visa_dir = ensure_dataset("visa", datasets_dir, delete_archive=True)
    print(f"MVTec AD ready: {mvtec_dir}\nVisA ready:     {visa_dir}", flush=True)

    print("\n=== [Stage 0.4] Verifying 27 Locked Dev Manifests (15 MVTec + 12 VisA) ===", flush=True)
    manifest_hashes: dict[str, dict[str, str]] = {"mvtec_ad": {}, "visa": {}}
    for cat in DATASET_SOURCES["mvtec_ad"]["categories"]:
        mpath = manifests_dir / "mvtec_ad" / f"{cat}.json"
        sp = load_locked_manifest_split(mpath, mvtec_dir, mask_size=(224, 224))
        manifest_hashes["mvtec_ad"][cat] = sp["manifest_sha256"]
        assert len(sp["splits"]["build"]["paths"]) > 0 and len(sp["splits"]["test"]["paths"]) > 0
    print(f"Verified 15/15 MVTec AD manifests OK.", flush=True)

    for cat in DATASET_SOURCES["visa"]["categories"]:
        mpath = manifests_dir / "visa" / f"{cat}.json"
        sp = load_locked_manifest_split(mpath, visa_dir, mask_size=(224, 224))
        manifest_hashes["visa"][cat] = sp["manifest_sha256"]
        assert len(sp["splits"]["build"]["paths"]) > 0 and len(sp["splits"]["test"]["paths"]) > 0
    print(f"Verified 12/12 VisA manifests OK.", flush=True)

    print("\n=== [Stage 0.5] Locking Pre-Registered Protocol (H1, H2, H3, H4) ===", flush=True)
    code_hashes = hash_source_tree(work_dir / "sc203_bplus")
    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "primary_metric": "aupro_05_all_regions",
        "bootstrap_resamples": 10000,
        "bootstrap_unit": "paired_image_cluster_within_category",
        "non_inferiority_margin_pp": 0.50,
        "hypotheses": {
            "H1": "Full-rank (tau=0.99): adaptive-INT8 raw bytes <= 0.90 * top-INT8 AND CI95_low(delta) > -0.50 pp",
            "H2": "Hard raw byte caps (64/128/256/512 KiB, primary=256 KiB): win if CI > +0.50, lose if CI < -0.50, equiv if CI in [-0.50, +0.50]",
            "H4": "Codec upgrade (2D-DCT Packed-INT4 + QR vs Raw INT4 vs INT8 vs FP16): promote INT4 to blind iff CI95_low(INT4 - FP16) > -0.50 pp with lower raw bytes; pick DCT iff beats Raw INT4 on sin_theta_max & AUPRO",
            "H3": "Blind generalization (BTAD 3 + MPDD 6 + MVTec LOCO 5 + MVTec AD 2 8): run ONCE after locking v3-locked SHA-256 post Stage 2",
        },
        "code_sha256": code_hashes,
        "dev_manifest_sha256": manifest_hashes,
    }
    proto_path = drive_out / "protocol_v3.json"
    proto_bytes = (json.dumps(protocol, indent=2) + "\n").encode("utf-8")
    proto_path.write_bytes(proto_bytes)
    proto_sha = sha256(proto_bytes).hexdigest()

    verified = {
        "status": "PASS",
        "protocol_sha256": proto_sha,
        "gpu_name": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "mvtec_dir": str(mvtec_dir),
        "visa_dir": str(visa_dir),
        "dev_manifests_verified": 27,
    }
    (drive_out / "stage0_verified.json").write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
    print(f"\n[STAGE 0 COMPLETE] Protocol SHA-256: {proto_sha}", flush=True)
    return verified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    ap.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/SC203_FINAL_MODEL"))
    ap.add_argument("--datasets-dir", type=Path, default=Path("/content/datasets"))
    ap.add_argument("--manifests-dir", type=Path, default=Path("/content/work/manifests"))
    args = ap.parse_args()
    run_stage0(args.work_dir, args.drive_out, args.datasets_dir, args.manifests_dir)


if __name__ == "__main__":
    main()
