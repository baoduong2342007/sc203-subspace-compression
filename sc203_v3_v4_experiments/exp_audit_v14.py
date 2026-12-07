"""Recompute the V14 audit tables from the committed CSV/JSON files only. Writes audit_v14/*.csv."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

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


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(HERE / run / "per_category.csv")


def arm(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    return df[df.tag == tag].set_index(["dataset", "category"])[METRICS]


def verdicts() -> pd.DataFrame:
    rows = []
    for name, v in json.loads((HERE / "outputs_v14_final_dev27" / "bootstrap_verdicts.json").read_text(encoding="utf-8")).items():
        for scope, d, ci in (
            ("eq_macro", v["eq_macro_delta_mean_pp"], v["eq_macro_ci95"]),
            ("mvtec_ad", v["mvtec_delta_mean_pp"], v["mvtec_ci95"]),
            ("visa", v["visa_delta_mean_pp"], v["visa_ci95"]),
        ):
            rows.append({"contrast": name, "scope": scope, "delta_pp": d, "ci_low": ci[0], "ci_high": ci[1], "verdict": protocol_verdict(*ci)})
    return pd.DataFrame(rows)


def deltas() -> pd.DataFrame:
    """Class-mean differences by dataset, and split by whether the class was used for tuning in V7-V14."""
    v14, v7 = load("outputs_v14_final_dev27"), load("outputs_v7_dev27")
    rng = np.random.default_rng(0)
    rows = []
    for a, b in PAIRS:
        d = arm(v14, a) - arm(v7, b)
        pilot = np.array([i in PILOT10 for i in d.index])
        ds = d.index.get_level_values("dataset")
        for scope, keep in (("all27", pilot | ~pilot), ("pilot10", pilot), ("other17", ~pilot)):
            for m in METRICS:
                mv, vi = (d[m][keep & (ds == x)].to_numpy() for x in ("mvtec_ad", "visa"))
                boot = 0.5 * sum(x[rng.integers(0, len(x), (10_000, len(x)))].mean(1) for x in (mv, vi))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({"a": a, "b": b, "classes": scope, "metric": m, "mvtec_ad": mv.mean(), "visa": vi.mean(),
                             "eq_macro": 0.5 * (mv.mean() + vi.mean()), "class_boot_low": lo, "class_boot_high": hi})
    return pd.DataFrame(rows)


def ledger() -> pd.DataFrame:
    """How many arms were scored against test labels before the final configuration was chosen."""
    rows = []
    for f in sorted(HERE.glob("outputs*/per_category.csv")):
        d = pd.read_csv(f)
        rows.append({"run": f.parent.name, "arms": d.tag.nunique(), "classes": d.groupby(["dataset", "category"]).ngroups})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, df in (("verdicts", verdicts()), ("deltas_v14_vs_v7", deltas()), ("arm_ledger", ledger())):
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n")
        print(f"\n== {name}\n{df.round(3).to_string()}")


if __name__ == "__main__":
    main()
