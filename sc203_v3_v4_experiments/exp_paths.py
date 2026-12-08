"""Data, encoder and manifest locations. Override with environment variables instead of editing the runners."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
_BASE = r"D:\APCS\year 2\sc203 Scientific Method\test"
_HANDOFF = REPO / "legacy_handoff" / "test"
_MANIFEST_DIRS = {
    "mvtec_ad": _HANDOFF / "patchcore-compression" / "cache",
    "visa": _HANDOFF / "sota-competitors-benchmark" / "data" / "visa" / "manifests",
}


def _path(env: str, default: str) -> Path:
    return Path(os.environ.get(env, default))


MVTEC_RAW = _path("SC203_MVTEC_ROOT", _BASE + r"\cg-mix-experiment\data\mvtec_ad")
VISA_RAW = _path("SC203_VISA_ROOT", _BASE + r"\sota-competitors-benchmark\data\visa")
ENC_V2_PATH = _path("SC203_DINOV2_PATH", _BASE + r"\patchcore-hybrid-agreement\models\encoders-subspace\dinov2-base-reg4-block10-fp16.safetensors")
ENC_V3_PATH = _path("SC203_DINOV3_PATH", _BASE + r"\patchcore-hybrid-agreement\models\encoders-subspace\dinov3-base-block12-fp16.safetensors")
ENC_WRN50_PATH = _path("SC203_WRN50_PATH", _BASE + r"\patchcore-hybrid-agreement\models\encoders\wide-resnet50-layer1-layer2-fp16.safetensors")
REF_STAGE1_H12 = _path("SC203_REF_STAGE1_H12", str(REPO / "sc203_bplus" / "results" / "stage1_h1_h2.csv"))
REF_STAGE1_H4 = _path("SC203_REF_STAGE1_H4", str(REPO / "sc203_bplus" / "results" / "stage1_h4_codecs.csv"))
STAGE1_MAPS_CACHE = _path("SC203_STAGE1_MAPS_CACHE", _BASE + r"\newwest result\07_caches_and_checkpoints\maps_cache")


def locked_manifest(dataset: str, category: str) -> Path:
    """Return the split manifest after checking it against protocol_v3.json (LF and CRLF checkouts both accepted)."""
    local = HERE / "manifests" / dataset / f"{category}.json"
    path = local if local.exists() else _MANIFEST_DIRS[dataset] / f"{category}.json"
    protocol = json.loads((REPO / "sc203_bplus" / "results" / "protocol_v3.json").read_text(encoding="utf-8"))
    raw_lf = path.read_bytes().replace(b"\r\n", b"\n")
    digests = {sha256(raw_lf).hexdigest(), sha256(raw_lf.replace(b"\n", b"\r\n")).hexdigest()}
    if protocol["dev_manifest_sha256"][dataset][category] not in digests:
        raise ValueError(f"{path} does not match the manifest locked in protocol_v3.json")
    return path


def run_fingerprint(*extra: Path) -> str:
    """Hash of every runner/module here, sc203_bplus core code and the given files; used to reject stale checkpoints."""
    files = sorted(HERE.glob("run_*.py")) + [p for p in sorted(HERE.glob("exp_*.py")) if p.name != "exp_audit_v14.py"] + sorted((REPO / "sc203_bplus").glob("*.py"))
    h = sha256()
    for p in [*files, *extra]:
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()
