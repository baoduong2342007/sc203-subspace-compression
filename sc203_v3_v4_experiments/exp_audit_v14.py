"""Recompute the V14 audit tables from the committed CSV/JSON files only. Writes audit_v14/*.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from exp_small_bootstrap import protocol_verdict

HERE = Path(__file__).resolve().parent
OUT = HERE / "audit_v14"
PILOT10 = {("mvtec_ad", c) for c in ("transistor", "tile", "cable", "screw", "wood")} | {
    ("visa", c) for c in ("pcb4", "pcb3", "pcb2", "chewinggum", "cashew")
}
METRICS = ["aupro_05_pct", "small_aupro_05_pct", "pixel_ap_pct", "image_auroc_pct"]
PAIRS = [
    ("V14_final_w55_autohflip_256k", "V7_dual_v3b59_896_w45_256k"),
    ("V14_final_singlepass_256k", "V7_dual_v3b59_896_w45_256k"),
    ("V14_final_autohflip_128k", "V7_dual_v3b59_896_w35_128k"),
    ("V14_final_autohflip_64k", "V7_dual_v3b59_896_w35_64k"),
]


def load(run: str) -> list[dict[str, str]]:
    with (HERE / run / "per_category.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def arm(rows: list[dict[str, str]], tag: str) -> dict[tuple[str, str], dict[str, float]]:
    return {
        (r["dataset"], r["category"]): {m: float(r[m]) for m in METRICS}
        for r in rows
        if r["tag"] == tag
    }


def verdicts() -> list[dict]:
    rows = []
    data = json.loads((HERE / "outputs_v14_final_dev27" / "bootstrap_verdicts.json").read_text(encoding="utf-8"))
    for name, v in data.items():
        for scope, d, ci in (
            ("eq_macro", v["eq_macro_delta_mean_pp"], v["eq_macro_ci95"]),
            ("mvtec_ad", v["mvtec_delta_mean_pp"], v["mvtec_ci95"]),
            ("visa", v["visa_delta_mean_pp"], v["visa_ci95"]),
        ):
            rows.append({
                "contrast": name,
                "scope": scope,
                "delta_pp": float(d),
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "verdict": protocol_verdict(*ci),
            })
    return rows


def deltas() -> list[dict]:
    """Class-mean differences by dataset, and split by whether the class was used for tuning in V7-V14."""
    v14, v7 = load("outputs_v14_final_dev27"), load("outputs_v7_dev27")
    rng = np.random.default_rng(0)
    rows = []
    for a, b in PAIRS:
        da, db = arm(v14, a), arm(v7, b)
        keys = sorted(set(da) & set(db))
        pilot = np.array([k in PILOT10 for k in keys])
        ds = np.array([k[0] for k in keys])
        for scope, keep in (("all27", np.ones(len(keys), dtype=bool)), ("pilot10", pilot), ("other17", ~pilot)):
            for m in METRICS:
                diff = np.array([da[k][m] - db[k][m] for k in keys], dtype=np.float64)
                mv, vi = (diff[keep & (ds == x)] for x in ("mvtec_ad", "visa"))
                boot = 0.5 * sum(x[rng.integers(0, len(x), (10_000, len(x)))].mean(1) for x in (mv, vi))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({
                    "a": a,
                    "b": b,
                    "classes": scope,
                    "metric": m,
                    "mvtec_ad": float(mv.mean()),
                    "visa": float(vi.mean()),
                    "eq_macro": float(0.5 * (mv.mean() + vi.mean())),
                    "class_boot_low": float(lo),
                    "class_boot_high": float(hi),
                })
    return rows


def ledger() -> list[dict]:
    """How many arms were scored against test labels before the final configuration was chosen."""
    rows = []
    for f in sorted(HERE.glob("outputs*/per_category.csv")):
        with f.open(encoding="utf-8", newline="") as fh:
            data = list(csv.DictReader(fh))
        rows.append({
            "run": f.parent.name,
            "arms": len({r["tag"] for r in data}),
            "classes": len({(r["dataset"], r["category"]) for r in data}),
        })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in (r[c] for c in cols)])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, rows in (("verdicts", verdicts()), ("deltas_v14_vs_v7", deltas()), ("arm_ledger", ledger())):
        _write_csv(OUT / f"{name}.csv", rows)
        print(f"\n== {name} ({len(rows)} rows)")
        for r in rows:
            print(" ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
