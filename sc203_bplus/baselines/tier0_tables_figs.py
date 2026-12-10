"""SC203 baseline package — Tier-0 builder (CPU only: numpy, pandas, matplotlib; no torch/scipy).

Collects every existing per-class result CSV into one long table with a unified schema, adds the
Stage-8 GPU baseline CSV when present, and writes:

  raw_csv/  dev27_per_class_all_arms.csv, dev27_macro_by_arm.csv,
            holdouts_per_class_all_arms.csv, bootstrap_stats_summary.csv
  tables/   table1_dev27_main, table2_holdouts, table3a_ablation_64k, table3b_inference_audit (.csv + .md)
  figures/  fig1_pareto_hero, fig2_multimetric_2x2, fig3_perclass_delta_64k,
            fig4_forest_cis, fig5_ladder_64k (.png + .pdf)
  checks.json  published-number parity + Stage-7/Stage-1 C0 parity + pending GPU arms

Aggregation follows the locked Stage-0 rule: equal-dataset macro 0.5*MVTec-15 + 0.5*VisA-12.
Byte columns are raw packed SC3B bytes unless named zip/zstd/lzma.

Usage:  python sc203_bplus/baselines/tier0_tables_figs.py [--results-dir ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats as bstats  # noqa: E402  (standalone import keeps torch out of this CPU script)

PKG = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = PKG / "results"
DEFAULT_OUT = DEFAULT_RESULTS / "baseline_package_v1"
REPO_ROOT = PKG.parent

METRICS = ["aupro_05_pct", "aupro_30_pct", "small_aupro_05_pct", "pixel_ap_pct", "image_auroc_pct"]
BYTES = ["raw_kib", "zip_kib", "zstd_kib", "lzma_kib"]
SCHEMA = [
    "dataset", "subset", "category", "method", "budget", "tag", "seed", "arch", "source", "eval_tag",
    *BYTES, "score_ms_per_img", *METRICS,
]
BUDGET_ORDER = ["fixed", "full", "512k", "256k", "128k", "64k", "32k", "16k"]
PUBLISHED = {  # Dev-27 equal-macro AUPRO@0.05 reported in TONG_KET / Stage-7 reports
    ("top_fp16", "full"): 84.07,
    ("Bplus_int8", "full"): 84.06,
    ("Bplus_int8", "256k"): 83.93,
    ("Bplus_int8", "64k"): 81.59,
    ("C0_dct4", "full"): 83.66,
    ("C0_dct4", "64k"): 82.69,
    ("S2_gptq4", "full"): 83.98,
    ("S2_gptq4", "128k"): 83.84,
    ("S2_gptq4", "64k"): 83.17,
    ("fp32_matched", "64k"): 83.35,
    ("top_int8", "64k"): 77.75,
    ("int4_raw", "64k"): 77.25,
}
# Stage-8 GPU arms (filled when stage8_baselines/stage8_dev27_per_cat.csv exists)
GPU_ARMS = {
    "mean_only": "A1 floor: ||x-mu||^2",
    "diag_gauss": "A2 floor: diagonal Gaussian (variance + 1e-3*mean variance floor)",
    "maha_lw": "A3 anchor: full Ledoit-Wolf Mahalanobis",
    "lw_minor": "A4 eigen-weighted minor (S2 cols, a few fewer to pay for weights)",
    "top_S2": "A5 top side + left-DCT + INT4 + S2",
    "top_fp32_matched": "A5 top side FP32 at INT4 rank",
    "coreset1pct_knn": "A6 PatchCore ceiling: 1% greedy coreset kNN",
    "rand10pct_knn": "A6 random 10% subsample kNN",
    "kmeans_knn": "A7 k-means centroids INT8 kNN",
    "S2_784only": "A8 S2 single scale 784",
    "S2_392only": "A8 S2 single scale 392",
    "s14_S2_gptq4": "A9 DINOv2-S/14 + S2",
}
LABEL = {
    "top_fp16": "Top FP16 (reference)", "top_int8": "Top INT8", "minor_fp16": "Minor FP16",
    "Bplus_int8": "SC203 B+ (INT8)", "Bplus_strided": "B+ strided minor", "int4_raw": "Raw INT4 (minor)",
    "C0_dct4": "SC203 v3 C0 (2D-DCT INT4)", "C1_dctL4": "C1 left-DCT INT4", "S1_clip4": "S1 clip INT4",
    "S2_gptq4": "SC203 S2 (GPTQ INT4)", "fp32_matched": "FP32 minor, same cols", "haar_left4": "Haar-left INT4",
    "top_int4_raw": "Top raw INT4", "top_int4_dct": "Top 2D-DCT INT4",
    "s14_top_fp16": "S/14 Top FP16", "s14_top_int8": "S/14 Top INT8", "s14_Bplus_int8": "S/14 B+ (INT8)",
    "s14_int4_raw": "S/14 Raw INT4", "s14_C0_dct4": "S/14 C0", **{k: v.split(": ", 1)[-1] for k, v in GPU_ARMS.items()},
}
LABEL.update({
    "mean_only": "Mean-only ||x-mu||^2", "diag_gauss": "Diagonal Gaussian", "maha_lw": "Mahalanobis (LW, full)",
    "lw_minor": "Eigen-weighted minor", "top_S2": "Top + S2 (fair top)", "top_fp32_matched": "Top FP32, same cols",
    "coreset1pct_knn": "Coreset 1% kNN", "rand10pct_knn": "Random 10% kNN", "kmeans_knn": "k-means kNN (INT8)",
    "S2_784only": "S2 784-only", "S2_392only": "S2 392-only", "s14_S2_gptq4": "S/14 + S2",
})


# ---------------------------------------------------------------------------
# Loading: every source mapped to the unified long schema
# ---------------------------------------------------------------------------

def _budget_from_tag(tag: str) -> str:
    for b in ("512k", "256k", "128k", "64k", "32k", "16k", "full"):
        if tag.endswith("_" + b):
            return b
    return "full"


def _frame(df: pd.DataFrame, method: str, budget: str, source: str, *, eval_tag: str = "dev27",
           arch: str = "b14", subset: str = "all", seed: int = 0) -> pd.DataFrame:
    out = pd.DataFrame({
        "dataset": df["dataset"].values,
        "subset": df["subset"].values if "subset" in df.columns else subset,
        "category": df["category"].values,
        "method": method,
        "budget": budget,
        "seed": df["seed"].values if "seed" in df.columns else seed,
        "arch": arch,
        "source": source,
        "eval_tag": eval_tag,
    })
    for c in [*BYTES, "score_ms_per_img", *METRICS]:
        out[c] = pd.to_numeric(df[c], errors="coerce").values if c in df.columns else np.nan
    out["tag"] = f"{method}_{budget}"
    return out[SCHEMA]


def load_dev27(results: Path, stage8_dir: Path) -> tuple[pd.DataFrame, dict]:
    parts: list[pd.DataFrame] = []
    checks: dict = {}

    h12 = pd.read_csv(results / "stage1_h1_h2.csv")
    map12 = {"top_fp16": "top_fp16", "top_int8": "top_int8", "adaptive_int8": "Bplus_int8",
             "adaptive_fp16": "minor_fp16", "minor_strided_int8": "Bplus_strided"}
    for tag, g in h12.groupby("tag"):
        stem = tag.rsplit("_", 1)[0]
        if stem in map12:
            parts.append(_frame(g, map12[stem], _budget_from_tag(tag), "stage1_h1_h2.csv"))

    h4 = pd.read_csv(results / "stage1_h4_codecs.csv")
    map4 = {"adaptive_int4_raw": "int4_raw", "adaptive_int4_dct": "C0_dct4",
            "top_int4_raw": "top_int4_raw", "top_int4_dct": "top_int4_dct"}
    for tag, g in h4.groupby("tag"):
        stem = tag.rsplit("_", 1)[0]
        if stem in map4:
            parts.append(_frame(g, map4[stem], _budget_from_tag(tag), "stage1_h4_codecs.csv"))

    s7 = pd.read_csv(results / "stage7_v3_optim" / "dev27" / "stage7_dev27_per_cat.csv")
    map7 = {"S2": "S2_gptq4", "S1": "S1_clip4", "C1": "C1_dctL4"}
    for (arm, bud), g in s7.groupby(["arm", "budget"]):
        if arm in map7:
            parts.append(_frame(g, map7[arm], bud, "stage7_dev27_per_cat.csv"))
    # Parity: Stage-7 C0 / top_fp16 must reproduce Stage-1 per class (Stage-7 protocol claims bit-exact)
    par = []
    for arm, bud in (("C0", "full"), ("C0", "128k"), ("C0", "64k"), ("top_fp16_full", "full")):
        a = s7[(s7["arm"] == arm) & (s7["budget"] == bud)].set_index(["dataset", "category"])["aupro_05_pct"]
        src = h4 if arm == "C0" else h12
        tag = f"adaptive_int4_dct_{bud}" if arm == "C0" else "top_fp16_full"
        b = src[src["tag"] == tag].set_index(["dataset", "category"])["aupro_05_pct"]
        par.append(float((a - b).abs().max()))
    checks["stage7_vs_stage1_max_abs_aupro_diff_pp"] = max(par)

    m1 = pd.read_csv(results / "stage6_v3_geometry" / "stage6_m1_rotation_per_cat.csv")
    for (bud, arm), g in m1.groupby(["budget", "arm"]):
        if arm == "fp32_matched":
            parts.append(_frame(g, "fp32_matched", bud, "stage6_m1_rotation_per_cat.csv"))
        elif arm == "int4_haar_left":
            parts.append(_frame(g, "haar_left4", bud, "stage6_m1_rotation_per_cat.csv"))

    s14 = pd.read_csv(results / "stage3_s14.csv")
    map14 = {"top_fp16": "s14_top_fp16", "top_int8": "s14_top_int8", "adaptive_int8": "s14_Bplus_int8",
             "adaptive_int4_raw": "s14_int4_raw", "adaptive_int4_dct": "s14_C0_dct4"}
    for tag, g in s14.groupby("model"):
        stem = tag.rsplit("_", 1)[0]
        if stem in map14:
            parts.append(_frame(g, map14[stem], _budget_from_tag(tag), "stage3_s14.csv", arch="s14"))

    nb = pd.read_csv(results / "stage3_nbuild.csv")
    for (n, tag), g in nb.groupby(["n_build", "model"]):
        stem = tag.rsplit("_", 1)[0]
        nb_map = {"adaptive_int8": "Bplus_int8", "top_int8": "top_int8", "adaptive_int4_dct": "C0_dct4"}
        if stem in nb_map:
            gm = g.groupby(["dataset", "category"], as_index=False).mean(numeric_only=True)
            m = nb_map[stem] + f"_N{int(n)}"
            parts.append(_frame(gm, m, _budget_from_tag(tag), "stage3_nbuild.csv (mean of 3 seeds)"))

    s8 = stage8_dir / "stage8_dev27_per_cat.csv"
    if s8.is_file():
        g8 = pd.read_csv(s8)
        if "subset" not in g8.columns:
            g8["subset"] = "all"
        g8["source"] = "stage8_dev27_per_cat.csv"
        g8["eval_tag"] = "dev27"
        g8["tag"] = g8["method"] + "_" + g8["budget"]
        for c in SCHEMA:
            if c not in g8.columns:
                g8[c] = np.nan
        # Stage 8 re-runs some S/14 arms that Stage 3 already published: check parity, keep Stage 3 as canonical
        existing = pd.concat(parts, ignore_index=True)
        ekeys = existing.set_index(["method", "budget", "dataset", "category"])["aupro_05_pct"]
        k8 = pd.MultiIndex.from_frame(g8[["method", "budget", "dataset", "category"]])
        dup = k8.isin(ekeys.index)
        if dup.any():
            diff = np.abs(g8.loc[dup, "aupro_05_pct"].to_numpy(dtype=float) - ekeys.reindex(k8[dup]).to_numpy(dtype=float))
            checks["stage8_vs_published_duplicate_rows"] = int(dup.sum())
            checks["stage8_vs_published_max_abs_aupro_diff_pp"] = float(np.nanmax(diff))
        g8 = g8.loc[~dup]
        # k-means seeds (0,1,2 at 64k) are averaged per class in per_class(); seed spread stays in the raw CSV
        parts.append(g8[SCHEMA])
        checks["stage8_rows"] = int(len(g8))
    else:
        checks["stage8_rows"] = 0

    dev = pd.concat(parts, ignore_index=True)
    dev = dev[dev["dataset"].isin(["mvtec_ad", "visa"])].copy()

    # Lossless sizes of re-serialized existing banks (zlib-6 / zstd-19 / LZMA) from the Stage-8 pass
    ll = stage8_dir / "stage8_lossless_sizes.csv"
    if ll.is_file():
        lz = pd.read_csv(ll).set_index(["method", "budget", "dataset", "category"])
        key = pd.MultiIndex.from_frame(dev[["method", "budget", "dataset", "category"]])
        hit = key.isin(lz.index)
        for c in ("zip_kib", "zstd_kib", "lzma_kib"):
            vals = lz.reindex(key[hit])[c].to_numpy()
            dev.loc[hit, c] = np.where(np.isfinite(vals), vals, dev.loc[hit, c].to_numpy())
        # Byte parity: re-serialized raw size must equal the published raw size (bytes are GPU-independent)
        raw_l = lz.reindex(key[hit])["raw_kib"].to_numpy()
        checks["lossless_raw_kib_max_abs_diff"] = float(np.nanmax(np.abs(raw_l - dev.loc[hit, "raw_kib"].to_numpy()))) if hit.any() else None
        checks["lossless_rows_merged"] = int(hit.sum())

    # Cross-GPU drift: published arms re-scored inside the Stage-8 run vs the L4 Stage 1/7 CSVs
    ref = stage8_dir / "stage8_reference_rows.csv"
    if ref.is_file():
        rr = pd.read_csv(ref)
        drift = {}
        for (m, b), g in rr.groupby(["method", "budget"]):
            pub = dev[(dev["method"] == m) & (dev["budget"] == b)].set_index(["dataset", "category"])["aupro_05_pct"]
            j = g.set_index(["dataset", "category"])["aupro_05_pct"].to_frame("s8").join(pub.rename("pub"), how="inner")
            if j.empty:
                continue
            d = j["s8"] - j["pub"]
            mv = d.loc[d.index.get_level_values(0) == "mvtec_ad"].mean()
            vi = d.loc[d.index.get_level_values(0) == "visa"].mean()
            drift[f"{m}@{b}"] = {"n_classes": int(len(d)), "max_abs_pp": float(d.abs().max()), "mean_abs_pp": float(d.abs().mean()),
                                 "macro_delta_pp": float(0.5 * mv + 0.5 * vi) if np.isfinite(mv) and np.isfinite(vi) else None}
        checks["cross_gpu_reference_drift"] = drift
    return dev, checks


def resolve_stage8_dir(out: Path, explicit: Path | None) -> tuple[Path, str, str | None]:
    """Prefer canonical L4 results; fall back to T4, then any stage8_baselines_* sorted by name.

    Returns (dir, gpu_tier, gpu_name).
    """
    if explicit is not None:
        cands = [explicit]
    else:
        raw_dir = out / "raw_csv"
        canonical = raw_dir / "stage8_baselines"
        t4 = raw_dir / "stage8_baselines_t4"
        others = (
            sorted(p for p in raw_dir.glob("stage8_baselines_*") if p.is_dir() and p.name != "stage8_baselines_t4")
            if raw_dir.is_dir()
            else []
        )
        cands = [canonical, t4, *others]
    for c in cands:
        if c is not None and (c / "stage8_dev27_per_cat.csv").is_file():
            tier = "unknown"
            gpu_name: str | None = None
            for meta in sorted(c.glob("stage8_meta_*.json")):
                doc = json.loads(meta.read_text(encoding="utf-8"))
                rt = doc.get("runtime", {})
                tier = rt.get("gpu_tier", doc.get("gpu_tier", tier))
                gpu_name = rt.get("gpu_name", doc.get("gpu_name", gpu_name))
            return c, tier, gpu_name
    return cands[0], "none", None


def load_holdouts(results: Path, stage8_dir: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    mapb = {"top_fp16": "top_fp16", "top_int8": "top_int8", "adaptive_int8": "Bplus_int8",
            "adaptive_int4_raw": "int4_raw", "adaptive_int4_dct": "C0_dct4"}
    for f, tagname in (("stage4_mpdd.csv", "blind_s4"), ("stage4_loco.csv", "blind_s4"),
                       ("stage4_ad2_public.csv", "blind_s4"), ("stage4_btad.csv", "recheck_s4_descriptive")):
        df = pd.read_csv(results / f)
        if "subset" not in df.columns:
            df["subset"] = df["split"] if "split" in df.columns else "all"
        for tag, g in df.groupby("model"):
            stem = tag.rsplit("_", 1)[0]
            if stem in mapb:
                parts.append(_frame(g, mapb[stem], _budget_from_tag(tag), f, eval_tag=tagname))
    pl = pd.read_csv(results / "stage7_v3_optim" / "postlock" / "stage7_postlock_per_cat.csv")
    for (arm, bud), g in pl.groupby(["arm", "budget"]):
        if arm == "S2":
            parts.append(_frame(g, "S2_gptq4", bud, "stage7_postlock_per_cat.csv", eval_tag="postlock_s7_not_blind"))
    s8 = stage8_dir / "stage8_holdouts_per_cat.csv"
    if s8.is_file():
        g8 = pd.read_csv(s8)
        g8["source"] = "stage8_holdouts_per_cat.csv"
        g8["eval_tag"] = "postlock_s8_not_blind"
        g8["tag"] = g8["method"] + "_" + g8["budget"]
        for c in SCHEMA:
            if c not in g8.columns:
                g8[c] = np.nan
        parts.append(g8[SCHEMA])
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Aggregation & statistics
# ---------------------------------------------------------------------------

def per_class(dev: pd.DataFrame) -> pd.DataFrame:
    """Collapse seeds: one row per (method, budget, dataset, category)."""
    keys = ["method", "budget", "arch", "dataset", "category"]
    return dev.groupby(keys, as_index=False)[[*BYTES, "score_ms_per_img", *METRICS]].mean()


def macro_table(pc: pd.DataFrame, *, strict_dev27: bool = True) -> pd.DataFrame:
    rows = []
    for (m, b, a), g in pc.groupby(["method", "budget", "arch"]):
        mv, vi = g[g["dataset"] == "mvtec_ad"], g[g["dataset"] == "visa"]
        if mv.empty or vi.empty:
            continue
        if strict_dev27 and (len(mv) != 15 or len(vi) != 12):
            continue
        row = {"method": m, "budget": b, "arch": a, "n_mvtec": len(mv), "n_visa": len(vi),
               "label": LABEL.get(m.split("_N")[0], m) + (f" (N_build={m.split('_N')[1]})" if "_N" in m else "")}
        for c in BYTES:
            row[c + "_mean"] = float(g[c].mean()) if g[c].notna().all() else np.nan
        row["raw_kib_max"] = float(g["raw_kib"].max()) if g["raw_kib"].notna().all() else np.nan
        row["score_ms_per_img"] = float(g["score_ms_per_img"].mean()) if g["score_ms_per_img"].notna().all() else np.nan
        for c in METRICS:
            if mv[c].notna().all() and vi[c].notna().all():
                row[f"mvtec_{c}"] = float(mv[c].mean())
                row[f"visa_{c}"] = float(vi[c].mean())
                row[f"macro_{c}"] = 0.5 * row[f"mvtec_{c}"] + 0.5 * row[f"visa_{c}"]
            else:
                row[f"mvtec_{c}"] = row[f"visa_{c}"] = row[f"macro_{c}"] = np.nan
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["method", "budget", "arch", "n_mvtec", "n_visa", "label"])
    out = pd.DataFrame(rows)
    out["_b"] = out["budget"].map({b: i for i, b in enumerate(BUDGET_ORDER)})
    return out.sort_values(["arch", "method", "_b"]).drop(columns="_b").reset_index(drop=True)


def paired_deltas(pc: pd.DataFrame, a: tuple[str, str], b: tuple[str, str], metric: str = "aupro_05_pct"):
    def pick(mb):
        s = pc[(pc["method"] == mb[0]) & (pc["budget"] == mb[1])].set_index(["dataset", "category"])[metric]
        return s
    sa, sb = pick(a), pick(b)
    j = pd.concat([sa.rename("a"), sb.rename("b")], axis=1, join="inner").dropna()
    if j.empty:
        return None
    j["d"] = j["a"] - j["b"]
    return j


def image_ci_lookup(results: Path, stage8_dir: Path) -> dict[tuple, tuple[float, float, float, str]]:
    """Existing paired image-cluster bootstrap CIs, keyed by ((ma,ba),(mb,bb))."""
    lut: dict[tuple, tuple[float, float, float, str]] = {}
    s1 = json.loads((results / "stage1_bootstrap_verdicts_v2_fixed.json").read_text(encoding="utf-8"))
    s1map = {
        "H1_adaptive_int8_vs_top_fp16_full": (("Bplus_int8", "full"), ("top_fp16", "full")),
        "H4_dct_int4_vs_top_fp16_full": (("C0_dct4", "full"), ("top_fp16", "full")),
        "H2_256k_adaptive_int8_vs_top_int8": (("Bplus_int8", "256k"), ("top_int8", "256k")),
        "H2_128k_adaptive_int8_vs_top_int8": (("Bplus_int8", "128k"), ("top_int8", "128k")),
        "H2_64k_adaptive_int8_vs_top_int8": (("Bplus_int8", "64k"), ("top_int8", "64k")),
        "H4_64k_dct_int4_vs_adaptive_int8": (("C0_dct4", "64k"), ("Bplus_int8", "64k")),
        "H4_64k_dct_int4_vs_raw_int4": (("C0_dct4", "64k"), ("int4_raw", "64k")),
    }
    for e in s1:
        if e["pair"] in s1map:
            lut[s1map[e["pair"]]] = (e["dev_delta_pp"], e["dev_ci95_low_pp"], e["dev_ci95_high_pp"], "stage1_bootstrap_verdicts_v2_fixed.json")
    ph = json.loads((results / "posthoc_fidelity_bootstrap_256k.json").read_text(encoding="utf-8"))
    for e in ph:
        if e["dataset"] == "dev_mvtec_visa" and e["contrast"] == "posthoc_dev_Bplus256_vs_FP16full":
            lut[(("Bplus_int8", "256k"), ("top_fp16", "full"))] = (e["delta_mean_pp"], e["ci95_low_pp"], e["ci95_high_pp"], "posthoc_fidelity_bootstrap_256k.json")
        if e["dataset"] == "dev_mvtec_visa" and e["contrast"] == "posthoc_dev_top8_256_vs_FP16full":
            lut[(("top_int8", "256k"), ("top_fp16", "full"))] = (e["delta_mean_pp"], e["ci95_low_pp"], e["ci95_high_pp"], "posthoc_fidelity_bootstrap_256k.json")
    s7 = json.loads((results / "stage7_v3_optim" / "dev27" / "stage7_dev27_bootstrap.json").read_text(encoding="utf-8"))
    s7map = {
        "PROMOTE_64k_S2_vs_C0": (("S2_gptq4", "64k"), ("C0_dct4", "64k")),
        "FULL_S2_vs_top_fp16_full": (("S2_gptq4", "full"), ("top_fp16", "full")),
        "GUARD_128k_S2_vs_C0": (("S2_gptq4", "128k"), ("C0_dct4", "128k")),
        "GUARD_full_S2_vs_C0": (("S2_gptq4", "full"), ("C0_dct4", "full")),
        "HEAD2HEAD_64k_S2_vs_S1": (("S2_gptq4", "64k"), ("S1_clip4", "64k")),
    }
    for k, key in s7map.items():
        e = s7[k]
        lut[key] = (e["boot_mean_pp"], e["ci95_low_pp"], e["ci95_high_pp"], "stage7_dev27_bootstrap.json")
    s8 = stage8_dir / "stage8_dev27_bootstrap.json"
    if s8.is_file():
        for e in json.loads(s8.read_text(encoding="utf-8")).values():
            ka = tuple(e["tag_a"].rsplit("_", 1))
            kb = tuple(e["tag_b"].rsplit("_", 1))
            lut[(ka, kb)] = (e["boot_mean_pp"], e["ci95_low_pp"], e["ci95_high_pp"], "stage8_dev27_bootstrap.json")
    return lut


AUDIT_PAIRS = [
    (("S2_gptq4", "full"), ("top_fp16", "full")),
    (("Bplus_int8", "full"), ("top_fp16", "full")),
    (("C0_dct4", "full"), ("top_fp16", "full")),
    (("Bplus_int8", "256k"), ("top_fp16", "full")),
    (("top_int8", "256k"), ("top_fp16", "full")),
    (("Bplus_int8", "256k"), ("top_int8", "256k")),
    (("Bplus_int8", "64k"), ("top_int8", "64k")),
    (("C0_dct4", "64k"), ("Bplus_int8", "64k")),
    (("S2_gptq4", "64k"), ("C0_dct4", "64k")),
    (("S2_gptq4", "64k"), ("S1_clip4", "64k")),
    (("S2_gptq4", "full"), ("C0_dct4", "full")),
    (("S2_gptq4", "64k"), ("top_fp16", "full")),
    (("S2_gptq4", "128k"), ("C0_dct4", "128k")),
    (("S2_gptq4", "64k"), ("top_S2", "64k")),
    (("S2_gptq4", "64k"), ("kmeans_knn", "64k")),
    (("S2_gptq4", "64k"), ("lw_minor", "64k")),
    (("S2_gptq4", "64k"), ("S2_784only", "64k")),
    (("S2_gptq4", "64k"), ("s14_S2_gptq4", "64k")),
    (("S2_gptq4", "full"), ("maha_lw", "fixed")),
    (("S2_gptq4", "64k"), ("mean_only", "fixed")),
]


def inference_audit(pc: pd.DataFrame, lut: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    for a, b in AUDIT_PAIRS:
        j = paired_deltas(pc, a, b)
        name = f"{a[0]}@{a[1]} vs {b[0]}@{b[1]}"
        if j is None:
            rows.append({"comparison": name, "status": "pending (Stage-8 GPU)"})
            continue
        dm = j.loc["mvtec_ad", "d"].to_numpy() if "mvtec_ad" in j.index.get_level_values(0) else np.array([])
        dv = j.loc["visa", "d"].to_numpy() if "visa" in j.index.get_level_values(0) else np.array([])
        if dm.size == 0 or dv.size == 0:
            rows.append({"comparison": name, "status": "missing one dataset"})
            continue
        bca = bstats.stratified_bca_ci([dm, dv], n_boot=n_boot)
        p = bstats.stratified_sign_flip_p([dm, dv], n_flip=n_boot)
        w, t, l = bstats.win_tie_loss(j["d"].to_numpy())
        worst = j["d"].idxmin()
        img = lut.get((a, b))
        rows.append({
            "comparison": name, "status": "ok", "n_classes": int(len(j)),
            "macro_delta_pp": bca["theta_pp"],
            "img_ci_low_pp": img[1] if img else np.nan, "img_ci_high_pp": img[2] if img else np.nan,
            "img_verdict": bstats.verdict_from_ci(img[1], img[2]) if img else "n/a",
            "img_ci_source": (img[3] + (" (k-means seed 0 only; macro Δ = 3-seed mean)" if "kmeans_knn" in (a[0], b[0]) else "")) if img else "",
            "class_bca_low_pp": bca["ci_low_pp"], "class_bca_high_pp": bca["ci_high_pp"],
            "class_verdict": bstats.verdict_from_ci(bca["ci_low_pp"], bca["ci_high_pp"]),
            "bca_method": bca["method"], "sign_flip_p": p,
            "win": w, "tie": t, "loss": l,
            "worst_class": f"{worst[0]}/{worst[1]}", "worst_delta_pp": float(j["d"].min()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_md(df: pd.DataFrame, path: Path, title: str, notes: list[str] | None = None) -> None:
    cols = list(df.columns)
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |", "|" + "|".join(" --- " for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if notes:
        lines += ["", *[f"- {n}" for n in notes]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


T1_ROWS = [
    ("Reference / ceilings", [("top_fp16", "full", "b14"), ("maha_lw", "fixed", "b14"),
                              ("coreset1pct_knn", "fixed", "b14"), ("rand10pct_knn", "fixed", "b14")]),
    ("Floors", [("mean_only", "fixed", "b14"), ("diag_gauss", "fixed", "b14")]),
    ("Matched-byte controls", [("top_int8", "256k", "b14"), ("top_int8", "128k", "b14"), ("top_int8", "64k", "b14"),
                               ("top_S2", "128k", "b14"), ("top_S2", "64k", "b14"),
                               ("kmeans_knn", "128k", "b14"), ("kmeans_knn", "64k", "b14"),
                               ("lw_minor", "64k", "b14"), ("int4_raw", "64k", "b14"),
                               ("s14_Bplus_int8", "64k", "s14"), ("s14_S2_gptq4", "64k", "s14")]),
    ("SC203", [("Bplus_int8", "full", "b14"), ("Bplus_int8", "256k", "b14"), ("Bplus_int8", "128k", "b14"),
               ("Bplus_int8", "64k", "b14"), ("C0_dct4", "full", "b14"), ("C0_dct4", "128k", "b14"),
               ("C0_dct4", "64k", "b14"), ("S2_gptq4", "full", "b14"), ("S2_gptq4", "128k", "b14"),
               ("S2_gptq4", "64k", "b14"), ("S2_gptq4", "32k", "b14"), ("S2_gptq4", "16k", "b14"),
               ("fp32_matched", "128k", "b14"), ("fp32_matched", "64k", "b14")]),
]


def table1(mac: pd.DataFrame, lut: dict) -> pd.DataFrame:
    ref = mac[(mac["method"] == "top_fp16") & (mac["budget"] == "full") & (mac["arch"] == "b14")].iloc[0]
    rows = []
    for grp, items in T1_ROWS:
        for m, b, a in items:
            r = mac[(mac["method"] == m) & (mac["budget"] == b) & (mac["arch"] == a)]
            base = {"Group": grp, "Method": LABEL.get(m, m), "Budget": b}
            if r.empty:
                rows.append({**base, "Raw KiB (unw27)": "pending", "Zip KiB": "", "Zstd KiB": "", "ms/img": "",
                             "MVTec @5": "", "VisA @5": "", "Macro @5": "", "Δ vs FP16 [img CI] verdict": "",
                             "SP5-Q25": "", "AUPRO@30": "", "PixelAP": "", "I-AUROC": ""})
                continue
            r = r.iloc[0]
            img = lut.get(((m, b), ("top_fp16", "full")))
            d = r["macro_aupro_05_pct"] - ref["macro_aupro_05_pct"]
            # 3 decimals + verdict decided BEFORE rounding (e.g. C0 full lower bound -0.5006 is INCONCLUSIVE)
            dtxt = f"{d:+.3f}" + (f" [{img[1]:+.3f}, {img[2]:+.3f}] {bstats.verdict_from_ci(img[1], img[2])}" if img else "")
            rows.append({**base, "Raw KiB (unw27)": _fmt(r["raw_kib_mean"], 1), "Zip KiB": _fmt(r["zip_kib_mean"], 1),
                         "Zstd KiB": _fmt(r["zstd_kib_mean"], 1), "ms/img": _fmt(r["score_ms_per_img"], 1),
                         "MVTec @5": _fmt(r["mvtec_aupro_05_pct"]), "VisA @5": _fmt(r["visa_aupro_05_pct"]),
                         "Macro @5": _fmt(r["macro_aupro_05_pct"]), "Δ vs FP16 [img CI] verdict": dtxt,
                         "SP5-Q25": _fmt(r["macro_small_aupro_05_pct"]),
                         "AUPRO@30": _fmt(r["macro_aupro_30_pct"]), "PixelAP": _fmt(r["macro_pixel_ap_pct"]),
                         "I-AUROC": _fmt(r["macro_image_auroc_pct"])})
    return pd.DataFrame(rows)


def literature_block(repo_root: Path) -> pd.DataFrame:
    f = repo_root / "patchcore_control" / "results" / "patchcore_vs_sc203_mvtec15.csv"
    if not f.is_file():
        return pd.DataFrame()
    df = pd.read_csv(f)
    keep = df["config"].str.contains("Original · Amazon FP32 10%|Original · Amazon FP32 1%|AnomalyDINO|hybrid-agreement|dino-two", regex=True)
    out = df[keep][["config", "backbone", "bank_kib", "aupro_05_pct", "aupro_30_pct", "image_auroc_pct"]].copy()
    out.insert(1, "Provenance", ["internal prior prototype (Repo 2)" if c in ("dino-two", "hybrid-agreement") else "upstream method, team re-run"
                                 for c in out["config"]])
    out["bank_kib"] = out["bank_kib"].map(lambda v: f"{float(v):.1f}")
    for c in ("aupro_05_pct", "aupro_30_pct", "image_auroc_pct"):
        out[c] = out[c].map(lambda v: f"{float(v):.2f}")
    out.columns = ["Method (MVTec-15 only)", "Provenance", "Backbone", "Bank KiB", "AUPRO@5", "AUPRO@30", "I-AUROC"]
    return out


HOLDOUT_COLS = [("mpdd", "all", "MPDD"), ("mvtec_loco", "structural", "LOCO-S"), ("mvtec_loco", "logical", "LOCO-L"),
                ("mvtec_loco", "all", "LOCO-all"), ("mvtec_ad2", "test_public", "AD2-pub"), ("btad", "all", "BTAD*")]
T2_ROWS = [("top_fp16", "full"), ("Bplus_int8", "full"), ("Bplus_int8", "256k"), ("top_int8", "256k"),
           ("Bplus_int8", "64k"), ("top_int8", "64k"), ("C0_dct4", "full"), ("C0_dct4", "128k"), ("C0_dct4", "64k"),
           ("int4_raw", "64k"), ("S2_gptq4", "full"), ("S2_gptq4", "128k"), ("S2_gptq4", "64k"),
           ("mean_only", "fixed"), ("top_S2", "64k"), ("kmeans_knn", "64k"), ("coreset1pct_knn", "fixed")]


def table2(hold: pd.DataFrame, mac: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, b in T2_ROWS:
        sub = hold[(hold["method"] == m) & (hold["budget"] == b)]
        tags = set(sub["eval_tag"].unique())
        if not tags:
            tag_txt = "pending"
        elif "blind_s4" in tags:
            tag_txt = "blind_s4" + (" (BTAD*: recheck)" if "recheck_s4_descriptive" in tags else "")
        else:
            tag_txt = ", ".join(sorted(tags))
        dv = mac[(mac["method"] == m) & (mac["budget"] == b) & (mac["arch"] == "b14")]
        row = {"Method": LABEL.get(m, m), "Budget": b, "Eval tag": tag_txt,
               "Dev-27 @5 / AP": (f"{dv.iloc[0]['macro_aupro_05_pct']:.2f} / {dv.iloc[0]['macro_pixel_ap_pct']:.2f}" if not dv.empty else "—")}
        for ds, ss, name in HOLDOUT_COLS:
            g = sub[(sub["dataset"] == ds) & (sub["subset"] == ss)]
            row[name] = f"{g['aupro_05_pct'].mean():.2f} / {g['pixel_ap_pct'].mean():.2f}" if not g.empty else "—"
        rows.append(row)
    return pd.DataFrame(rows)


T3A_GROUPS = [
    ("A. Same 64 KiB cap (Δ vs S2@64k is a like-for-like comparison)", [
        ("fp32_matched", "64k"), ("S2_gptq4", "64k"), ("S1_clip4", "64k"), ("C1_dctL4", "64k"), ("C0_dct4", "64k"),
        ("haar_left4", "64k"), ("Bplus_int8", "64k"), ("int4_raw", "64k"), ("top_int8", "64k"), ("lw_minor", "64k"),
        ("S2_784only", "64k"), ("S2_392only", "64k"), ("top_S2", "64k"), ("kmeans_knn", "64k")]),
    ("B. Other sizes (no Δ: different byte budget)", [
        ("top_fp16", "full"), ("Bplus_strided", "128k"), ("diag_gauss", "fixed"), ("mean_only", "fixed")]),
    ("C. Few-shot sensitivity, N_build in {16, 64, 128} (Stage 3, mean of 3 seeds; no Δ)", [
        ("Bplus_int8_N16", "full"), ("Bplus_int8_N64", "full"), ("Bplus_int8_N128", "full"),
        ("Bplus_int8_N16", "256k"), ("Bplus_int8_N128", "256k"), ("top_int8_N16", "256k"), ("top_int8_N128", "256k"),
        ("Bplus_int8_N16", "64k"), ("Bplus_int8_N128", "64k"), ("C0_dct4_N16", "64k"), ("C0_dct4_N128", "64k")]),
]


def table3a(mac: pd.DataFrame) -> pd.DataFrame:
    s2 = mac[(mac["method"] == "S2_gptq4") & (mac["budget"] == "64k")].iloc[0]["macro_aupro_05_pct"]
    rows = []
    for grp, items in T3A_GROUPS:
        for m, b in items:
            r = mac[(mac["method"] == m) & (mac["budget"] == b)]
            name = LABEL.get(m.split("_N")[0], m) + (f" N_build={m.split('_N')[1]}" if "_N" in m else "")
            if r.empty:
                rows.append({"Group": grp, "Variant": name, "Budget": b, "Raw KiB (unw27)": "pending", "Macro @5": "",
                             "Δ vs S2@64k": "", "MVTec @5": "", "VisA @5": "", "I-AUROC": ""})
                continue
            r = r.iloc[0]
            delta = f"{r['macro_aupro_05_pct'] - s2:+.2f}" if grp.startswith("A.") else "—"
            rows.append({"Group": grp, "Variant": name, "Budget": b, "Raw KiB (unw27)": _fmt(r["raw_kib_mean"], 1),
                         "Macro @5": _fmt(r["macro_aupro_05_pct"]), "Δ vs S2@64k": delta,
                         "MVTec @5": _fmt(r["mvtec_aupro_05_pct"]), "VisA @5": _fmt(r["visa_aupro_05_pct"]),
                         "I-AUROC": _fmt(r["macro_image_auroc_pct"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

STYLE = {
    "S2_gptq4": ("#c0392b", "-", "o", 2.6), "C0_dct4": ("#16a085", "-", "s", 1.6),
    "Bplus_int8": ("#2e6fd8", "-", "D", 1.8), "top_int8": ("#555555", "-", "v", 1.4),
    "int4_raw": ("#aaaaaa", ":", "x", 1.2), "fp32_matched": ("#111111", "--", ".", 1.0),
    "s14_Bplus_int8": ("#8e44ad", "-.", "^", 1.2), "top_S2": ("#e67e22", "-", "P", 1.8),
    "kmeans_knn": ("#9a7d0a", "-", "*", 1.6), "s14_S2_gptq4": ("#8e44ad", "-", "^", 1.6),
    "S2_784only": ("#c0392b", ":", "<", 1.2),
}
CURVES = ["top_int8", "int4_raw", "Bplus_int8", "C0_dct4", "S2_gptq4", "fp32_matched", "s14_Bplus_int8",
          "top_S2", "kmeans_knn", "s14_S2_gptq4", "S2_784only"]
ANCHORS = ["mean_only", "diag_gauss", "maha_lw", "coreset1pct_knn", "rand10pct_knn"]


def _save(fig, out: Path, stem: str) -> list[str]:
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, dpi=170 if ext == "png" else None, bbox_inches="tight")
        paths.append(p.name)
    return paths


def _curve(mac, m, metric):
    g = mac[(mac["method"] == m) & (mac["budget"] != "fixed")].dropna(subset=[metric])
    g = g.sort_values("raw_kib_mean")
    return g["raw_kib_mean"].to_numpy(), g[metric].to_numpy(), g


def fig_pareto(mac: pd.DataFrame, out: Path, plt) -> list[str]:
    ref = mac[(mac["method"] == "top_fp16") & (mac["budget"] == "full")].iloc[0]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    y0 = ref["macro_aupro_05_pct"]
    ax.axhspan(y0 - 0.5, y0 + 0.5, color="#f4d03f", alpha=0.25, lw=0, label="FP16 full ±0.50 pp (equivalence band)")
    ax.scatter([ref["raw_kib_mean"]], [y0], marker="*", s=180, color="black", zorder=5, label=f"Top FP16 full ({ref['raw_kib_mean']:.0f} KiB)")
    plotted: list[float] = [y0]
    for m in CURVES:
        x, y, g = _curve(mac, m, "macro_aupro_05_pct")
        if len(x) == 0:
            continue
        plotted += list(y)
        c, ls, mk, lw = STYLE[m]
        ax.plot(x, y, ls=ls, marker=mk, color=c, lw=lw, ms=5, label=LABEL[m])
        if m in ("Bplus_int8", "top_int8", "C0_dct4", "S2_gptq4"):
            col = "zstd_kib_mean" if g["zstd_kib_mean"].notna().any() else "zip_kib_mean"
            for _, r in g[g["budget"].isin(["full", "128k", "64k"])].iterrows():
                if np.isfinite(r[col]):
                    ax.annotate("", xy=(r[col], r["macro_aupro_05_pct"]), xytext=(r["raw_kib_mean"], r["macro_aupro_05_pct"]),
                                arrowprops=dict(arrowstyle="->", color=c, lw=0.9, alpha=0.7))
    for m in ANCHORS:
        r = mac[(mac["method"] == m)]
        if not r.empty:
            r = r.iloc[0]
            plotted.append(float(r["macro_aupro_05_pct"]))
            ax.scatter([r["raw_kib_mean"]], [r["macro_aupro_05_pct"]], marker="X", s=70, color="#34495e", zorder=4)
            ax.annotate(LABEL[m], (r["raw_kib_mean"], r["macro_aupro_05_pct"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Per-class bank size, raw packed KiB (log2). Arrows: raw → lossless (zstd if run, else ZIP)")
    ax.set_ylabel("Dev-27 equal-macro AUPRO@0.05 (%)")
    ax.set_title("Quality per byte on Dev-27 (15 MVTec AD + 12 VisA)", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylim(np.nanmin(plotted) - 0.8, y0 + 1.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", ncol=2, framealpha=0.9)
    pending = [LABEL[m] for m in ["top_S2", "kmeans_knn", "s14_S2_gptq4", "S2_784only", *ANCHORS] if mac[mac["method"] == m].empty]
    if pending:
        fig.text(0.01, -0.02, "Pending Stage-8 GPU arms (not yet plotted): " + ", ".join(pending), fontsize=7.5, color="#7f8c8d")
    paths = _save(fig, out, "fig1_pareto_hero")
    plt.close(fig)
    return paths


def fig_multimetric(mac: pd.DataFrame, out: Path, plt) -> list[str]:
    panels = [("macro_aupro_05_pct", "AUPRO@0.05 (%)"), ("macro_aupro_30_pct", "AUPRO@0.30 (%)"),
              ("macro_pixel_ap_pct", "Pixel AP (%)"), ("macro_image_auroc_pct", "Image AUROC (%)")]
    ref = mac[(mac["method"] == "top_fp16") & (mac["budget"] == "full")].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, (metric, name) in zip(axes.ravel(), panels, strict=True):
        ax.axhline(ref[metric], color="black", ls="--", lw=0.9)
        for m in ["top_int8", "Bplus_int8", "C0_dct4", "S2_gptq4", "top_S2", "kmeans_knn", "s14_S2_gptq4"]:
            x, y, _ = _curve(mac, m, metric)
            if len(x):
                c, ls, mk, lw = STYLE[m]
                ax.plot(x, y, ls=ls, marker=mk, color=c, lw=lw, ms=4, label=LABEL[m])
        ax.set_xscale("log", base=2)
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(True, which="both", alpha=0.25)
    axes[1, 0].set_xlabel("Raw packed KiB (log2)")
    axes[1, 1].set_xlabel("Raw packed KiB (log2)")
    axes[0, 0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Dev-27 equal-macro metrics vs bank size (dashed: Top FP16 full)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    paths = _save(fig, out, "fig2_multimetric_2x2")
    plt.close(fig)
    return paths


def fig_perclass(pc: pd.DataFrame, out: Path, plt) -> list[str]:
    d1 = paired_deltas(pc, ("S2_gptq4", "64k"), ("top_fp16", "full"))
    comp = ("top_S2", "64k") if not pc[(pc["method"] == "top_S2") & (pc["budget"] == "64k")].empty else ("top_int8", "64k")
    d2 = paired_deltas(pc, ("S2_gptq4", "64k"), comp)
    j = pd.concat([d1["d"].rename("vs_fp16"), d2["d"].rename("vs_top")], axis=1).reset_index()
    j = j.sort_values(["dataset", "vs_fp16"])
    fig, ax = plt.subplots(figsize=(8.4, 8.6))
    ypos = np.arange(len(j))
    ax.axvspan(-0.5, 0.5, color="#f4d03f", alpha=0.25, lw=0)
    ax.axvline(0, color="black", lw=0.8)
    ax.hlines(ypos, j["vs_fp16"], j["vs_top"], color="#bbbbbb", lw=1)
    ax.scatter(j["vs_fp16"], ypos, color="#c0392b", s=28, zorder=3, label="S2@64k − Top FP16 full")
    ax.scatter(j["vs_top"], ypos, color="#555555", marker="^", s=30, zorder=3, label=f"S2@64k − {LABEL[comp[0]]}@64k")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{'MV' if r.dataset == 'mvtec_ad' else 'VI'} · {r.category}" for r in j.itertuples()], fontsize=8)
    ax.set_xlabel("Per-class Δ AUPRO@0.05 (pp); band = ±0.50 pp")
    ax.set_title("Per-class effect at 64 KiB (Dev-27)", loc="left", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.25)
    paths = _save(fig, out, "fig3_perclass_delta_64k")
    plt.close(fig)
    return paths


def fig_forest(audit: pd.DataFrame, out: Path, plt) -> list[str]:
    a = audit[audit["status"] == "ok"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.6, 0.55 * len(a) + 1.6))
    y = np.arange(len(a))[::-1]
    ax.axvspan(-0.5, 0.5, color="#f4d03f", alpha=0.25, lw=0)
    ax.axvline(0, color="black", lw=0.8)
    for yi, r in zip(y, a.itertuples(), strict=True):
        ax.plot([r.class_bca_low_pp, r.class_bca_high_pp], [yi, yi], color="#aed6f1", lw=7, solid_capstyle="butt")
        if np.isfinite(r.img_ci_low_pp):
            ax.plot([r.img_ci_low_pp, r.img_ci_high_pp], [yi, yi], color="#1b4f72", lw=2.2)
        ax.scatter([r.macro_delta_pp], [yi], color="#c0392b", zorder=3, s=22)
        ax.annotate(f"p={r.sign_flip_p:.3g}  W/T/L {int(r.win)}/{int(r.tie)}/{int(r.loss)}", (1.01, yi), xycoords=("axes fraction", "data"),
                    fontsize=7.5, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(a["comparison"], fontsize=8)
    ax.set_xlabel("Δ AUPRO@0.05 (pp). Dark: image-cluster 95% CI (published). Light: stratified class BCa 95% CI")
    ax.set_title("Image-level vs class-level uncertainty (Dev-27)", loc="left", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    paths = _save(fig, out, "fig4_forest_cis")
    plt.close(fig)
    return paths


def fig_ladder(mac: pd.DataFrame, out: Path, plt) -> list[str]:
    order = [("mean_only", "fixed"), ("diag_gauss", "fixed"), ("int4_raw", "64k"), ("top_int8", "64k"),
             ("top_S2", "64k"), ("kmeans_knn", "64k"), ("Bplus_int8", "64k"), ("C0_dct4", "64k"),
             ("S1_clip4", "64k"), ("S2_gptq4", "64k"), ("fp32_matched", "64k"), ("top_fp16", "full")]
    rows = []
    for m, b in order:
        r = mac[(mac["method"] == m) & (mac["budget"] == b)]
        if not r.empty:
            rows.append((LABEL[m] + ("" if b == "64k" else f" ({b}, {r.iloc[0]['raw_kib_mean']:.0f} KiB)"), r.iloc[0]["macro_aupro_05_pct"], m))
    fig, ax = plt.subplots(figsize=(9.0, 0.45 * len(rows) + 1.4))
    y = np.arange(len(rows))
    vals = [v for _, v, _ in rows]
    lo = min(vals) - 1.0
    cols = ["#c0392b" if m == "S2_gptq4" else ("#111111" if m in ("top_fp16", "fp32_matched") else "#7f8c8d") for _, _, m in rows]
    ax.barh(y, [v - lo for v in vals], left=lo, color=cols, height=0.62)
    for yi, (_, v, _) in zip(y, rows, strict=True):
        ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in rows], fontsize=8.5)
    names = [m for _, _, m in rows]
    if {"S2_gptq4", "fp32_matched", "top_fp16"} <= set(names):
        vs = {m: v for _, v, m in rows}
        ax.annotate(f"quantization −{vs['fp32_matched'] - vs['S2_gptq4']:.2f} pp", xy=(vs["S2_gptq4"], names.index("S2_gptq4")),
                    xytext=(lo + 0.3, names.index("S2_gptq4") + 0.45), fontsize=8, color="#c0392b")
        ax.annotate(f"rank truncation −{vs['top_fp16'] - vs['fp32_matched']:.2f} pp", xy=(vs["fp32_matched"], names.index("fp32_matched")),
                    xytext=(lo + 0.3, names.index("fp32_matched") + 0.45), fontsize=8)
    ax.set_xlabel("Dev-27 equal-macro AUPRO@0.05 (%) at 64 KiB (floors / references at their own size)")
    ax.set_title("64 KiB ladder: from floors to the FP16 reference", loc="left", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    paths = _save(fig, out, "fig5_ladder_64k")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--stage8-dir", type=Path, default=None, help="default: <out>/raw_csv/stage8_baselines (where cell 9 writes on Drive)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = args.results_dir
    stage8_dir, stage8_tier, stage8_gpu_name = resolve_stage8_dir(args.out, args.stage8_dir)
    out = args.out
    for sub in ("raw_csv", "tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    dev, checks = load_dev27(results, stage8_dir)
    checks["stage8_dir"] = stage8_dir.name
    checks["stage8_gpu_tier"] = stage8_tier
    checks["stage8_gpu_name"] = stage8_gpu_name
    hold = load_holdouts(results, stage8_dir)
    pc = per_class(dev)
    mac = macro_table(pc)
    lut = image_ci_lookup(results, stage8_dir)
    audit = inference_audit(pc, lut, args.n_boot)

    dev.to_csv(out / "raw_csv" / "dev27_per_class_all_arms.csv", index=False)
    hold.to_csv(out / "raw_csv" / "holdouts_per_class_all_arms.csv", index=False)
    mac.to_csv(out / "raw_csv" / "dev27_macro_by_arm.csv", index=False)
    audit.to_csv(out / "raw_csv" / "bootstrap_stats_summary.csv", index=False)

    t1 = table1(mac, lut)
    t1.to_csv(out / "tables" / "table1_dev27_main.csv", index=False)
    lit = literature_block(REPO_ROOT)
    notes1 = ["Quality columns: equal-dataset macro 0.5·MVTec-15 + 0.5·VisA-12 (locked Stage-0 rule).",
              "Byte columns (Raw / Zip / Zstd KiB): UNWEIGHTED mean over the 27 classes (unw27, same convention as the Stage-7 report); "
              "TONG_KET reports equal-macro bytes, which differ by <= ~3 KiB (e.g. S2 full 155.74 unw27 vs 156.12 equal-macro).",
              "Δ vs FP16 = observed CSV macro difference (3 decimals); [..] = published paired image-cluster bootstrap 95% CI (centred on the "
              "bootstrap mean, so it can be shifted by 0.001–0.05 pp); the verdict is decided on unrounded bounds (C0 full: lower bound −0.5006 → INCONCLUSIVE).",
              "SP5-Q25 = AUPRO@0.05 restricted to the smallest 25% of defect regions.",
              "S2 encoding is an offline one-off cost (p50 274–303 ms/class, 56–63× C0); same SC3B container and decoder as C0, no extra online operation.",
              "'pending' rows are Stage-8 GPU arms (run notebooks/cell9_stage8_baselines.py on Colab L4/T4, then re-run this script)."]
    if stage8_tier not in ("L4", "none"):
        dr = checks.get("cross_gpu_reference_drift", {})
        worst = max((v["max_abs_pp"] for v in dr.values()), default=float("nan"))
        macro = max((abs(v["macro_delta_pp"]) for v in dr.values() if v["macro_delta_pp"] is not None), default=float("nan"))
        gpu_desc = f"{stage8_gpu_name} ({stage8_tier})" if stage8_gpu_name else stage8_tier
        notes1.insert(0, f"CROSS-GPU: Stage-8 arms were computed on {gpu_desc}, SC203 rows come from the L4 Stage 1/7 CSVs. "
                         f"Re-scoring the published arms on {gpu_desc} moved macro AUPRO@0.05 by at most {macro:.3f} pp "
                         f"(worst class {worst:.3f} pp); paired bootstrap CIs in stage8_dev27_bootstrap.json compare arms from the SAME run.")
    write_md(t1, out / "tables" / "table1_dev27_main.md", "Table 1 — Dev-27 main benchmark", notes1)
    if not lit.empty:
        lit.to_csv(out / "tables" / "table1b_literature_mvtec15.csv", index=False)
        write_md(lit, out / "tables" / "table1b_literature_mvtec15.md",
                 "Table 1b — Reference methods on MVTec-15 only (different backbones/resolutions; NOT on the equal-feature Pareto)", [
                     "Copied from patchcore_control/results/patchcore_vs_sc203_mvtec15.csv. AUPRO@0.30 is the metric most papers report; "
                     "AUPRO@0.05 is SC203's primary endpoint and is much lower for every method.",
                     "SC203 MVTec AD uses the 5e811ba center-crop mask alignment; upstream protocols may differ in preprocessing."])

    t2 = table2(hold, mac)
    t2.to_csv(out / "tables" / "table2_holdouts.csv", index=False)
    write_md(t2, out / "tables" / "table2_holdouts.md", "Table 2 — Holdout transfer (cells: AUPRO@0.05 / Pixel AP, equal-category mean)", [
        "blind_s4 = MPDD / LOCO / AD2-pub opened once in Stage 4; BTAD* = 3-class descriptive re-check (no bootstrap). "
        "postlock_* = re-evaluation after those sets were opened (NOT blind); Stage 7 post-lock did not run BTAD (—).",
        "MVTec AD 2: H2 @256k B+ vs top-INT8 is a formal LOSS on AUPRO@0.05 (−2.53 pp CSV / −2.50 pp boot); top@256 gains only in <0.2% regions "
        "while losing Pixel AP (Stage-5 detector shift).",
        "MVTec AD 2 post-lock @128k: S2 − C0 = −0.235 pp obs (−0.241 boot, CI95 [−0.464, −0.029]) — a real negative result; report it next to the 64k/full gains.",
        "LOCO: report structural, logical and all together (structural gains do not carry to logical)."])

    t3a = table3a(mac)
    t3a.to_csv(out / "tables" / "table3a_ablation_64k.csv", index=False)
    write_md(t3a, out / "tables" / "table3a_ablation_64k.md", "Table 3a — 64 KiB ablation & few-shot sensitivity", [
        "Only group A rows share the 64 KiB cap; Δ is shown only for them. Groups B/C sit at other sizes and are context, not head-to-head.",
        "Group C: Stage-3 N_build study, each value is the mean of 3 seeds per class, then equal-macro. Byte columns: unw27 mean."])
    t3b = audit.copy()
    t3b.to_csv(out / "tables" / "table3b_inference_audit.csv", index=False)
    show = t3b[t3b["status"] == "ok"][["comparison", "macro_delta_pp", "img_ci_low_pp", "img_ci_high_pp", "img_verdict",
                                       "class_bca_low_pp", "class_bca_high_pp", "class_verdict", "sign_flip_p",
                                       "win", "tie", "loss", "worst_class", "worst_delta_pp"]].copy()
    for c in ("macro_delta_pp", "img_ci_low_pp", "img_ci_high_pp", "class_bca_low_pp", "class_bca_high_pp", "worst_delta_pp"):
        show[c] = show[c].map(lambda v: _fmt(v, 3))
    show["sign_flip_p"] = show["sign_flip_p"].map(lambda v: f"{v:.4f}")
    for c in ("win", "tie", "loss"):
        show[c] = show[c].map(lambda v: str(int(v)))
    pend = t3b[t3b["status"] != "ok"]["comparison"].tolist()
    write_md(show, out / "tables" / "table3b_inference_audit.md", "Table 3b — Image-level vs class-level inference (Dev-27, AUPRO@0.05)", [
        "Estimand caveat: image-cluster CIs quantify test-image sampling uncertainty CONDITIONAL on these 27 fixed Dev classes; "
        "class BCa CIs quantify uncertainty when generalizing to unseen classes from the same two dataset strata (n = 15 + 12), "
        "so they are wider and lower-powered. Both are shown; neither replaces the locked protocol.",
        "Verdicts use the locked ±0.50 pp margin, not 0: WIN CI_low > +0.50; LOSS CI_high < −0.50; EQUIV CI inside [−0.50, +0.50]; else INCONCLUSIVE "
        "(so S2@128k vs C0@128k [+0.193, +0.371] is EQUIV although it excludes 0).",
        "S2 was promoted in Stage 7 by a separate pre-registered gate (Δ@64k ≥ +0.30 pp and Bonferroni 97.5% CI_low > 0), which it passed; "
        "the INCONCLUSIVE labels here are the ±0.50 vocabulary, not a reversal. ~92% of its 64k gain comes from VisA (+0.883) vs MVTec (+0.080).",
        "macro_delta_pp = observed CSV Δ; img CI is centred on the bootstrap mean (shift 0.001–0.05 pp).",
        "img CI: paired image-cluster bootstrap (10k, locked protocol) copied from published JSONs. class BCa: stratified paired class bootstrap, BCa, 10k. "
        "sign-flip p: stratified sign-flip permutation (10k). W/T/L: per-class Δ beyond ±0.50 pp.",
        *([f"Pending (Stage-8 GPU): {', '.join(pend)}"] if pend else [])])

    figs = []
    figs += fig_pareto(mac, out / "figures", plt)
    figs += fig_multimetric(mac, out / "figures", plt)
    figs += fig_perclass(pc, out / "figures", plt)
    figs += fig_forest(audit, out / "figures", plt)
    figs += fig_ladder(mac, out / "figures", plt)

    parity = {}
    for (m, b), pub in PUBLISHED.items():
        r = mac[(mac["method"] == m) & (mac["budget"] == b) & (mac["arch"] == "b14")]
        got = float(r.iloc[0]["macro_aupro_05_pct"]) if not r.empty else float("nan")
        parity[f"{m}@{b}"] = {"published": pub, "recomputed": round(got, 4), "abs_diff": round(abs(got - pub), 4)}
    # Self-contained Drive package: ship the exact scripts that produced / will extend it
    import shutil
    (out / "scripts").mkdir(parents=True, exist_ok=True)
    for src in (Path(__file__), Path(__file__).with_name("stats.py"), PKG / "runners" / "stage8_baselines.py",
                PKG / "notebooks" / "cell9_stage8_baselines.py"):
        if src.is_file():
            shutil.copy2(src, out / "scripts" / src.name)
    checks["published_parity"] = parity
    checks["published_parity_max_abs_diff"] = max(v["abs_diff"] for v in parity.values())
    checks["pending_gpu_arms"] = [k for k in GPU_ARMS if mac[mac["method"] == k].empty]
    checks["n_dev_rows"] = int(len(dev))
    checks["n_holdout_rows"] = int(len(hold))
    checks["figures"] = figs
    (out / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in checks.items() if k != "published_parity"}, indent=2, ensure_ascii=False))
    return checks


if __name__ == "__main__":
    main()
