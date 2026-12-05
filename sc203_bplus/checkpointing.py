"""Atomic checkpointing for Google Colab <-> Google Drive with SHA-256 read-back verification."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any


def stable_dict_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256(payload).hexdigest()


class AtomicDriveCheckpoint:
    """Per-unit atomic checkpoint manager.

    Writes JSON payload to `<key>.json.tmp`, flushes, verifies SHA-256 on read-back,
    atomically replaces `<key>.json`, and only then writes `<key>.DONE` containing the
    expected key hash + payload SHA-256. On resume, skips ONLY when both `.DONE` exists
    and both hashes match!
    """

    def __init__(self, root_dir: Path | str):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, unit_id: str) -> tuple[Path, Path, Path]:
        safe = unit_id.replace("/", "__").replace("\\", "__")
        data_p = self.root / f"{safe}.json"
        tmp_p = self.root / f"{safe}.json.tmp"
        done_p = self.root / f"{safe}.DONE"
        return data_p, tmp_p, done_p

    def is_done(self, unit_id: str, key_spec: dict) -> bool:
        data_p, _, done_p = self._paths(unit_id)
        if not (data_p.exists() and done_p.exists()):
            return False
        try:
            meta = json.loads(done_p.read_text(encoding="utf-8"))
            expected_key_hash = stable_dict_hash(key_spec)
            if meta.get("key_hash") != expected_key_hash:
                return False
            actual_sha = sha256(data_p.read_bytes()).hexdigest()
            return meta.get("payload_sha256") == actual_sha
        except Exception:
            return False

    def load(self, unit_id: str, key_spec: dict) -> Any | None:
        if not self.is_done(unit_id, key_spec):
            return None
        data_p, _, _ = self._paths(unit_id)
        return json.loads(data_p.read_text(encoding="utf-8"))

    def save(self, unit_id: str, key_spec: dict, payload: Any) -> str:
        data_p, tmp_p, done_p = self._paths(unit_id)
        raw = (json.dumps(payload, indent=2, default=str) + "\n").encode("utf-8")
        expected_sha = sha256(raw).hexdigest()

        tmp_p.write_bytes(raw)
        # Read-back verification before atomic replace
        read_back_sha = sha256(tmp_p.read_bytes()).hexdigest()
        if read_back_sha != expected_sha:
            tmp_p.unlink(missing_ok=True)
            raise IOError(f"Checkpoint read-back SHA-256 mismatch for {unit_id}")

        tmp_p.replace(data_p)
        # Final verification on target file before marking DONE
        final_sha = sha256(data_p.read_bytes()).hexdigest()
        if final_sha != expected_sha:
            raise IOError(f"Final checkpoint SHA-256 mismatch for {unit_id}")

        done_doc = {
            "unit_id": unit_id,
            "key_hash": stable_dict_hash(key_spec),
            "payload_sha256": final_sha,
            "key_spec": key_spec,
        }
        done_tmp = done_p.with_suffix(".DONE.tmp")
        done_tmp.write_text(json.dumps(done_doc, indent=2) + "\n", encoding="utf-8")
        done_tmp.replace(done_p)
        return final_sha
