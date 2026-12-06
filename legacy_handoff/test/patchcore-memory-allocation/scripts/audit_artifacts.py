"""Verify saved model hashes, byte ceilings, reload shapes and maximal feasible N."""

import argparse
import json
from pathlib import Path

import numpy as np

from patchcore_budget.io import sha256, write_csv, write_json
from patchcore_budget.model import BudgetMemory


def audit_run(run):
    if json.loads((run / "status.json").read_text())["status"] != "complete":
        raise ValueError(f"Incomplete run: {run}")
    result = []
    for folder, filename, key in (
        ("models", "selected_configs.json", "key"),
        ("candidate_models", "candidate_manifest.json", "candidate_key"),
    ):
        if not (run / filename).exists():
            continue
        for row in json.loads((run / filename).read_text()):
            if not row.get("feasible", row.get("status") == "selected"):
                continue
            path = run / folder / (row[key] + ".npz")
            model = BudgetMemory.load(path)
            size = path.stat().st_size
            if not (size == row["artifact_bytes"] <= row["budget_bytes"]):
                raise ValueError(f"Serialized size/budget mismatch: {path}")
            if sha256(path) != row["model_sha256"]:
                raise ValueError(f"Model hash changed: {path}")
            if model.bank.shape != (row["bank_count"], row["dimension"]):
                raise ValueError(f"Reloaded N/D mismatch: {path}")
            if model.storage()["artifact_bytes"] != size:
                raise ValueError(f"Roundtrip size mismatch: {path}")
            if row["bank_count"] < row["pool_patches"]:
                extra = BudgetMemory(
                    np.concatenate((model.bank, model.bank[:1])), model.mean, model.projection
                )
                if extra.storage()["artifact_bytes"] <= row["budget_bytes"]:
                    raise ValueError(f"Bank did not maximize N under its budget: {path}")
            result.append(
                {
                    "run": str(run),
                    "kind": folder,
                    "key": row[key],
                    "artifact_bytes": size,
                    "budget_bytes": row["budget_bytes"],
                    "model_sha256": row["model_sha256"],
                    "passed": True,
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output must be new or empty")
    rows = [row for run in args.runs for row in audit_run(run)]
    if not rows:
        raise ValueError("No model artifacts to audit")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "artifact_checks.csv", rows)
    write_json(
        args.out / "artifact_summary.json",
        {
            "passed": True,
            "files_checked": len(rows),
            "script_sha256": sha256(Path(__file__)),
            "checks": [
                "recorded hash",
                "byte ceiling",
                "reloaded N/D",
                "roundtrip byte count",
                "maximal N within pool",
            ],
        },
    )
    print(f"Artifact audit passed: {len(rows)} files")


if __name__ == "__main__":
    main()
