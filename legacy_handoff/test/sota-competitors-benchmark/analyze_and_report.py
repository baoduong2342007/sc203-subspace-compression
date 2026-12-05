"""Aggregate 3-dataset x 5-seed Hybrids, SOTA, region audits, and matched-FP16 3-trial hardware profiles."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from common import BTAD_CATEGORIES, CATEGORIES as MVTEC_CATEGORIES, HYBRID_DIR, ROOT, VISA_CATEGORIES

OUT_DIR = ROOT / "outputs"
HARM_DIR = OUT_DIR / "harmonized"
MS_DIR = OUT_DIR / "multiseed"
TF_DIR = OUT_DIR / "training_free_sota"
TR_DIR = OUT_DIR / "trainable_sota"
PROF_FP16_DIR = OUT_DIR / "profile_fp16"
PROF_LEGACY_DIR = OUT_DIR / "profile"

METRICS_10 = [
    "image_auroc",
    "image_ap",
    "small_aupro_05",
    "small_aupro_10",
    "small_aupro_30",
    "aupro_05",
    "aupro_10",
    "aupro_30",
    "pixel_auroc",
    "pixel_ap",
]
HEADLINE_METRICS_4 = ("image_auroc", "small_aupro_05", "aupro_30", "pixel_ap")
EXPLORATORY_NONINF_MARGIN_PP = {
    "image_auroc": 1.0,
    "image_ap": 1.0,
    "pixel_auroc": 1.0,
    "aupro_30": 2.0,
    "small_aupro_05": 3.0,
    "aupro_05": 3.0,
    "pixel_ap": 3.0,
}
HYBRIDS_6 = (
    "hybrid-agreement-compact",
    "compact__fine-context",
    "mix-dino",
    "mix-all",
    "hybrid-compact-mid",
    "cg-mix-b+c+d",
)
SOTA_10 = (
    "rad-dinov3-b16",
    "anomalydino-b14-reg4",
    "anomalydino-b14-reg4-submb",
    "subspacead-s14-reg-ev99",
    "subspacead-s14-reg-k48",
    "subspacead-b14-reg-ev99",
    "dinomaly-s14-reg4",
    "dinomaly-b14-reg4",
    "inp-former-b14-reg4",
    "supersimplenet-wrn50",
    "rd4ad-wrn50",
    "rd4ad-wrn50-200ep",
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_subspacead_fp16_map() -> dict[tuple[str, str, str], int]:
    p = OUT_DIR / "subspacead_fp16_measured_bytes.json"
    if not p.exists():
        return {}
    return {(r["dataset"], r["category"], r["model"]): int(r["fp16_npz_bytes"]) for r in load_json(p)}


def infer_fp16_artifact_bytes(row: dict, dataset_name: str, sub_fp16_map: dict[tuple[str, str, str], int]) -> int:
    """Return measured FP16-equivalent or sub-16-bit artifact byte size."""
    key = (dataset_name, row.get("category", ""), row.get("model", ""))
    if key in sub_fp16_map:
        return sub_fp16_map[key]
    fp16 = row.get("artifact_fp16_bytes")
    if fp16 is not None and fp16 != "":
        return int(fp16)
    return int(row["artifact_bytes"])


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def paired_stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, margin_pp: float = 1.0) -> dict:
    """Compute paired superiority + exploratory one-sided non-inferiority stats for (a - b)."""
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / np.sqrt(n) if n > 0 else 0.0
    t_crit_95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_crit_90 = float(stats.t.ppf(0.950, df=n - 1)) if n > 1 else 0.0
    t_lo, t_hi = mean_d - t_crit_95 * se_d, mean_d + t_crit_95 * se_d
    ci90_lo, ci90_hi = mean_d - t_crit_90 * se_d, mean_d + t_crit_90 * se_d

    idx = rng.integers(0, n, size=(10000, n))
    boot_means = diff[idx].mean(axis=1)
    boot_lo, boot_hi = np.percentile(boot_means, [2.5, 97.5])

    if np.allclose(diff, 0.0):
        w_stat, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        w_stat, p_val = float(res.statistic), float(res.pvalue)

    margin_frac = margin_pp / 100.0
    shifted = diff + margin_frac
    if se_d > 0.0 and n > 1:
        t_stat_noninf = (mean_d + margin_frac) / se_d
        one_sided_noninf_t_p = float(stats.t.sf(t_stat_noninf, df=n - 1))
    else:
        one_sided_noninf_t_p = 0.0 if (mean_d + margin_frac) > 0.0 else 1.0

    if np.allclose(shifted, 0.0):
        wilcoxon_noninf_p = 0.5
    else:
        res_ni = stats.wilcoxon(shifted, zero_method="wilcox", alternative="greater")
        wilcoxon_noninf_p = float(res_ni.pvalue)

    wins = int(np.sum(diff > 0.0005))
    ties = int(np.sum(np.abs(diff) <= 0.0005))
    losses = int(np.sum(diff < -0.0005))
    return {
        "n_classes": n,
        "mean_diff_pp": mean_d * 100.0,
        "sd_diff_pp": sd_d * 100.0,
        "t_ci95_lo_pp": t_lo * 100.0,
        "t_ci95_hi_pp": t_hi * 100.0,
        "ci90_lo_pp": ci90_lo * 100.0,
        "ci90_hi_pp": ci90_hi * 100.0,
        "boot_ci95_lo_pp": float(boot_lo * 100.0),
        "boot_ci95_hi_pp": float(boot_hi * 100.0),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_val,
        "exploratory_noninf_margin_pp": margin_pp,
        "one_sided_noninf_t_p": one_sided_noninf_t_p,
        "wilcoxon_noninf_p": wilcoxon_noninf_p,
        "noninf_t_pass_05": one_sided_noninf_t_p < 0.05,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def collect_sota_rows(base_dir: Path, family: str, dataset_name: str) -> list[dict]:
    rows = []
    ds_dir = base_dir / dataset_name
    if not ds_dir.exists():
        return rows
    for mdl_dir in sorted(ds_dir.iterdir()):
        if not mdl_dir.is_dir():
            continue
        for jf in sorted(mdl_dir.glob("*.json")):
            r = load_json(jf)
            r["family"] = family
            rows.append(r)
    return rows


def collect_multiscale_rows(dataset_name: str, categories: tuple[str, ...]) -> list[dict]:
    """Collect locked 5-seed S14/B14/Dual (v1 & v2) Multiscale-Subspace metrics."""
    specs = {
        "mvtec_ad": [
            ("multiscale-subspace-s14", "multiscale-subspace-s14-mvtec", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-b14", "multiscale-subspace-mvtec", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-dual", "multiscale-subspace-mvtec-dual", (0,)),
            ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-s14-mvtec", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-b14", "multiscale-subspace-v2-mvtec", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-dual", "multiscale-subspace-v2-mvtec-dual", (0, 1, 2, 3, 4)),
        ],
        "visa": [
            ("multiscale-subspace-s14", "multiscale-subspace-s14", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-b14", "multiscale-subspace", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-dual", "multiscale-subspace-dual", (0,)),
            ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-s14", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-b14", "multiscale-subspace-v2", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-dual", "multiscale-subspace-v2-dual", (0, 1, 2, 3, 4)),
        ],
        "kolektor_sdd2": [
            ("multiscale-subspace-s14", "multiscale-subspace-s14-kolektor", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-b14", "multiscale-subspace-kolektor", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-dual", "multiscale-subspace-kolektor-dual", (0,)),
            ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-s14-kolektor", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-b14", "multiscale-subspace-v2-kolektor", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-dual", "multiscale-subspace-v2-kolektor-dual", (0, 1, 2, 3, 4)),
        ],
        "btad": [
            ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-s14-btad", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-b14", "multiscale-subspace-v2-btad", (0, 1, 2, 3, 4)),
            ("multiscale-subspace-v2-dual", "multiscale-subspace-v2-btad-dual", (0, 1, 2, 3, 4)),
        ],
    }
    rows = []
    for mdl_name, folder, seeds in specs.get(dataset_name, []):
        base = HYBRID_DIR / "outputs" / folder
        if not base.exists():
            continue
        for s in seeds:
            for cat in categories:
                mp = base / f"seed{s}" / cat / "metrics.json"
                if not mp.exists():
                    continue
                d = load_json(mp)
                rows.append({
                    **d,
                    "dataset": dataset_name,
                    "family": "team_multiscale_subspace",
                    "model": mdl_name,
                    "scope": "per_class",
                    "artifact_bytes": int(d["bank_bytes"]),
                    "artifact_fp16_bytes": int(d["bank_bytes"]),
                    "backbone_bytes": int(d["encoder_bytes"]),
                    "build_seconds": float(d["fit_seconds"]),
                    "build_vram_peak_bytes": int(d["peak_inference_allocated_bytes"]),
                })
    return rows


def tag_hybrid_family(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        item = dict(r)
        item["family"] = "team_cgmix" if item["model"].startswith("cg-mix") else "team_hybrid"
        out.append(item)
    return out


def compute_multiseed_stats(rows: list[dict], expected_classes: int) -> tuple[dict, dict, dict]:
    by_model_seed: dict[tuple[str, int], list[dict]] = {}
    by_model_cat: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_model_seed.setdefault((r["model"], int(r["seed"])), []).append(r)
        by_model_cat.setdefault((r["model"], r["category"]), []).append(r)

    macro_ms: dict[str, tuple[int, dict[str, tuple[float, float]]]] = {}
    for mdl in sorted({m for m, _ in by_model_seed}):
        seeds_here = sorted({s for m, s in by_model_seed if m == mdl})
        if len(seeds_here) <= 1:
            continue
        seed_macros = {}
        for m_key in METRICS_10:
            vals = []
            for s in seeds_here:
                rs = by_model_seed[(mdl, s)]
                if len(rs) == expected_classes and all(x.get(m_key) is not None for x in rs):
                    vals.append(float(np.mean([x[m_key] for x in rs])))
            if len(vals) == len(seeds_here):
                seed_macros[m_key] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
        macro_ms[mdl] = (len(seeds_here), seed_macros)

    cat_ms_stats: dict[tuple[str, str, str], tuple[float, float]] = {}
    cat_means: dict[tuple[str, str, str], float] = {}
    for (mdl, cat), rs in by_model_cat.items():
        if len(rs) <= 1:
            continue
        for m_key in METRICS_10:
            vals = [x.get(m_key) for x in rs]
            if all(v is not None for v in vals):
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1))
                cat_means[(mdl, cat, m_key)] = mean_v
                cat_ms_stats[(mdl, cat, m_key)] = (mean_v, sd_v)
    return macro_ms, cat_means, cat_ms_stats


def build_multiclass_tables(
    dataset_name: str,
    categories: tuple[str, ...],
    multiseed_rows: list[dict],
    extra_s0_rows: list[dict],
    per_cat_csv_path: Path,
    macro_csv_path: Path,
    sub_fp16_map: dict[tuple[str, str, str], int],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    n_expected = len(categories)
    tf_rows = collect_sota_rows(TF_DIR, "training_free_sota", dataset_name)
    tr_rows = collect_sota_rows(TR_DIR, "trainable_sota", dataset_name)

    ms_s0 = [r for r in multiseed_rows if int(r.get("seed", 0)) == 0]
    all_s0_rows = ms_s0 + extra_s0_rows + tf_rows + tr_rows

    multiseed_stats, cat_means, cat_ms_stats = compute_multiseed_stats(multiseed_rows + extra_s0_rows, n_expected)

    per_cat_rows = []
    for r in all_s0_rows:
        item = dict(r)
        mdl = item["model"]
        cat = item["category"]
        item["artifact_fp16_bytes"] = infer_fp16_artifact_bytes(item, dataset_name, sub_fp16_map)
        item["multiseed_n"] = multiseed_stats[mdl][0] if mdl in multiseed_stats else 1
        for m_key in METRICS_10:
            if (mdl, cat, m_key) in cat_ms_stats:
                mv, sv = cat_ms_stats[(mdl, cat, m_key)]
                item[f"{m_key}_ms_mean"] = mv
                item[f"{m_key}_ms_sd"] = sv
            else:
                item[f"{m_key}_ms_mean"] = ""
                item[f"{m_key}_ms_sd"] = ""
        per_cat_rows.append(item)

    per_cat_fields = [
        "dataset", "family", "model", "category", "seed", "multiseed_n", "test_images",
        "artifact_bytes", "artifact_fp16_bytes", "backbone_bytes", "build_seconds", "build_vram_peak_bytes",
        *METRICS_10,
        *[f"{m}_ms_mean" for m in METRICS_10],
        *[f"{m}_ms_sd" for m in METRICS_10],
        "regions", "small_regions", "manifest_sha256",
    ]
    by_model: dict[tuple[str, str], list[dict]] = {}
    for r in per_cat_rows:
        by_model.setdefault((r["family"], r["model"]), []).append(r)

    complete_models = {
        key for key, rs in by_model.items()
        if len({r["category"] for r in rs if r["category"] in categories}) == n_expected
    }
    for (fam, mdl), rs in sorted(by_model.items()):
        if (fam, mdl) not in complete_models:
            cats_n = len({r["category"] for r in rs if r["category"] in categories})
            print(f"[WARN] {dataset_name} model {mdl} has {cats_n}/{n_expected} categories — skipping macro/per_cat")

    per_cat_rows = [r for r in per_cat_rows if (r["family"], r["model"]) in complete_models]
    with per_cat_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_cat_fields, extrasaction="ignore")
        w.writeheader()
        for r in per_cat_rows:
            w.writerow(r)

    macro_rows = []
    cat_vectors_ms: dict[str, dict[str, np.ndarray]] = {}
    cat_vectors_s0: dict[str, dict[str, np.ndarray]] = {}

    for (fam, mdl), rs in sorted(by_model.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if (fam, mdl) not in complete_models:
            continue
        by_cat = {r["category"]: r for r in rs}
        cats_present = [c for c in categories if c in by_cat]

        scope = by_cat[cats_present[0]].get("scope", "per_class")
        is_unified = scope in ("unified_15class", "unified_multiclass")
        art_mean_kib = float(np.mean([by_cat[c]["artifact_bytes"] for c in cats_present])) / 1024.0
        art_fp16_mean_kib = float(np.mean([by_cat[c]["artifact_fp16_bytes"] for c in cats_present])) / 1024.0
        row = {
            "family": fam,
            "model": mdl,
            "n_classes": len(cats_present),
            "seed_scope": f"seed_{rs[0].get('seed', 0)}",
            "multiseed_n": multiseed_stats[mdl][0] if mdl in multiseed_stats else 1,
            "scope": scope,
            "artifact_mean_kib": art_mean_kib,
            "artifact_max_kib": float(np.max([by_cat[c]["artifact_bytes"] for c in cats_present])) / 1024.0,
            "artifact_mean_mib": art_mean_kib / 1024.0,
            "artifact_fp16_mean_kib": art_fp16_mean_kib,
            "artifact_fp16_mean_mib": art_fp16_mean_kib / 1024.0,
            "backbone_mib": (
                float(np.mean([by_cat[c]["backbone_bytes"] for c in cats_present])) / 1048576.0
                if by_cat[cats_present[0]].get("backbone_bytes") is not None else ""
            ),
            "build_sec_mean": (
                float(np.mean([by_cat[c]["build_seconds"] for c in cats_present]))
                if by_cat[cats_present[0]].get("build_seconds") is not None else ""
            ),
            "build_sec_total": (
                (float(np.mean([by_cat[c]["build_seconds"] for c in cats_present])) if is_unified else float(np.sum([by_cat[c]["build_seconds"] for c in cats_present])))
                if by_cat[cats_present[0]].get("build_seconds") is not None else ""
            ),
            "build_vram_peak_mib": (
                float(np.max([by_cat[c]["build_vram_peak_bytes"] for c in cats_present])) / 1048576.0
                if by_cat[cats_present[0]].get("build_vram_peak_bytes") is not None else ""
            ),
        }
        if row["backbone_mib"] != "":
            bb_mib = float(row["backbone_mib"])
            row["deploy_all_total_mib"] = (
                bb_mib + row["artifact_mean_mib"]
                if is_unified
                else bb_mib + n_expected * row["artifact_mean_mib"]
            )
            row["deploy_fp16_total_mib"] = (
                bb_mib + row["artifact_fp16_mean_mib"]
                if is_unified
                else bb_mib + n_expected * row["artifact_fp16_mean_mib"]
            )
        else:
            row["deploy_all_total_mib"] = ""
            row["deploy_fp16_total_mib"] = ""

        vecs_ms, vecs_s0 = {}, {}
        for m_key in METRICS_10:
            vals = [by_cat[c].get(m_key) for c in cats_present]
            if all(v is not None for v in vals):
                row[f"{m_key}_pct"] = float(np.mean(vals) * 100.0)
                if len(cats_present) == n_expected:
                    vecs_ms[m_key] = np.array(
                        [cat_means.get((mdl, c, m_key), by_cat[c][m_key]) for c in categories],
                        dtype=np.float64,
                    )
                    vecs_s0[m_key] = np.array([by_cat[c][m_key] for c in categories], dtype=np.float64)
            else:
                row[f"{m_key}_pct"] = ""

            if mdl in multiseed_stats and m_key in multiseed_stats[mdl][1]:
                ms_mean, ms_sd = multiseed_stats[mdl][1][m_key]
                row[f"{m_key}_ms_mean_pct"] = ms_mean * 100.0
                row[f"{m_key}_ms_sd_pp"] = ms_sd * 100.0
            else:
                row[f"{m_key}_ms_mean_pct"] = ""
                row[f"{m_key}_ms_sd_pp"] = ""

        if len(cats_present) == n_expected:
            cat_vectors_ms[mdl] = vecs_ms
            cat_vectors_s0[mdl] = vecs_s0
        macro_rows.append(row)

    macro_fields = [
        "family", "model", "n_classes", "seed_scope", "multiseed_n", "scope",
        "artifact_mean_kib", "artifact_max_kib", "artifact_mean_mib",
        "artifact_fp16_mean_kib", "artifact_fp16_mean_mib",
        "backbone_mib", "deploy_all_total_mib", "deploy_fp16_total_mib",
        "build_sec_mean", "build_sec_total", "build_vram_peak_mib",
        *[f"{m}_pct" for m in METRICS_10],
        *[f"{m}_ms_mean_pct" for m in METRICS_10],
        *[f"{m}_ms_sd_pp" for m in METRICS_10],
    ]
    with macro_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=macro_fields)
        w.writeheader()
        for r in macro_rows:
            w.writerow(r)

    return cat_vectors_ms, cat_vectors_s0


def build_kolektor_table(sub_fp16_map: dict[tuple[str, str, str], int]) -> None:
    """Take seed 0 directly from ms_kol for all 6 official Hybrids (fixing Issue D); keep 2 exploratory 1-seed rows."""
    ms_kol_path = MS_DIR / "kolektor_sdd2_hybrids_5seeds.json"
    ms_kol = tag_hybrid_family(load_json(ms_kol_path)) if ms_kol_path.exists() else []
    ms_stats, _, _ = compute_multiseed_stats(ms_kol, 1)

    hybrids_s0 = [r for r in ms_kol if r["model"] in HYBRIDS_6 and int(r.get("seed", 0)) == 0]
    harm_kol = load_json(HARM_DIR / "kolektor_hybrids_10metrics.json")
    exploratory_kol = []
    for r in harm_kol:
        if r["model"].startswith("mix-coarse-dino"):
            item = dict(r)
            item["family"] = "team_exploratory_1seed"
            exploratory_kol.append(item)

    tf_kol = collect_sota_rows(TF_DIR, "training_free_sota", "kolektor_sdd2")
    tr_kol = collect_sota_rows(TR_DIR, "trainable_sota", "kolektor_sdd2")
    ms_sub_kol = collect_multiscale_rows("kolektor_sdd2", ("kolektor",))
    ms_sub_stats, _, _ = compute_multiseed_stats(ms_sub_kol, 1)
    ms_stats.update(ms_sub_stats)
    kol_rows = hybrids_s0 + [r for r in ms_sub_kol if int(r["seed"]) == 0] + exploratory_kol + tf_kol + tr_kol

    hist_csv = HYBRID_DIR / "outputs" / "kolektor-sdd2" / "historical-summary.csv"
    if hist_csv.exists():
        with hist_csv.open(encoding="utf-8-sig") as f:
            for hr in csv.DictReader(f):
                if hr["group"] == "Đối chứng":
                    kol_rows.append({
                        "dataset": "kolektor_sdd2",
                        "family": "team_legacy_4m",
                        "model": hr["configuration"],
                        "category": "kolektor",
                        "seed": hr["measured_seeds"],
                        "test_images": 1004,
                        "artifact_bytes": float(hr["bank_KiB"]) * 1024.0,
                        "image_auroc": float(hr["image_auroc_pct"]) / 100.0,
                        "small_aupro_05": float(hr["small_aupro_05_pct"]) / 100.0,
                        "aupro_05": float(hr["aupro_05_pct"]) / 100.0,
                        "aupro_30": float(hr["aupro_30_pct"]) / 100.0,
                    })

    kol_out = []
    for r in kol_rows:
        mdl = r["model"]
        art_kib = float(r["artifact_bytes"]) / 1024.0
        art_mib = art_kib / 1024.0
        fp16_bytes = infer_fp16_artifact_bytes(r, "kolektor_sdd2", sub_fp16_map)
        fp16_kib = float(fp16_bytes) / 1024.0
        fp16_mib = fp16_kib / 1024.0
        bb_mib = float(r["backbone_bytes"]) / 1048576.0 if r.get("backbone_bytes") else ""
        out_r = {
            "family": r["family"],
            "model": mdl,
            "seed": r.get("seed", 0),
            "multiseed_n": ms_stats[mdl][0] if mdl in ms_stats else 1,
            "artifact_kib": art_kib,
            "artifact_mib": art_mib,
            "artifact_fp16_kib": fp16_kib,
            "artifact_fp16_mib": fp16_mib,
            "backbone_mib": bb_mib,
            "deploy_total_mib": (bb_mib + art_mib) if bb_mib != "" else "",
            "deploy_fp16_total_mib": (bb_mib + fp16_mib) if bb_mib != "" else "",
            "build_sec": r.get("build_seconds") if r.get("build_seconds") is not None else "",
            "build_vram_peak_mib": float(r["build_vram_peak_bytes"]) / 1048576.0 if r.get("build_vram_peak_bytes") else "",
        }
        for m_key in METRICS_10:
            v = r.get(m_key)
            out_r[f"{m_key}_pct"] = float(v) * 100.0 if v is not None else ""
            if mdl in ms_stats and m_key in ms_stats[mdl][1]:
                ms_m, ms_sd = ms_stats[mdl][1][m_key]
                out_r[f"{m_key}_ms_mean_pct"] = ms_m * 100.0
                out_r[f"{m_key}_ms_sd_pp"] = ms_sd * 100.0
            else:
                out_r[f"{m_key}_ms_mean_pct"] = ""
                out_r[f"{m_key}_ms_sd_pp"] = ""
        kol_out.append(out_r)

    kol_fields = [
        "family", "model", "seed", "multiseed_n",
        "artifact_kib", "artifact_mib", "artifact_fp16_kib", "artifact_fp16_mib",
        "backbone_mib", "deploy_total_mib", "deploy_fp16_total_mib",
        "build_sec", "build_vram_peak_mib",
        *[f"{m}_pct" for m in METRICS_10],
        *[f"{m}_ms_mean_pct" for m in METRICS_10],
        *[f"{m}_ms_sd_pp" for m in METRICS_10],
    ]
    with (OUT_DIR / "kolektor_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kol_fields)
        w.writeheader()
        for r in kol_out:
            w.writerow(r)


def build_resource_tables() -> None:
    """Build matched-FP16 3-trial resource_profile_summary.csv + preserve legacy mixed-precision archive."""
    if PROF_FP16_DIR.exists():
        prof_rows = [load_json(p) for p in sorted(PROF_FP16_DIR.glob("*.json"))]
        prof_grouped = {}
        for r in prof_rows:
            prof_grouped.setdefault((r["dataset"], r["category"], r["model"]), []).append(r)

        summary = []
        for (ds, cat, mdl), rs in sorted(prof_grouped.items()):
            n = len(rs)
            t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
            fwd_p50s = np.array([x["fwd_p50_ms"] for x in rs], dtype=np.float64)
            e2e_p50s = np.array([x["e2e_p50_ms"] for x in rs], dtype=np.float64)
            fwd_sd = float(np.std(fwd_p50s, ddof=1)) if n > 1 else 0.0
            e2e_sd = float(np.std(e2e_p50s, ddof=1)) if n > 1 else 0.0
            rss_mib = float(np.mean([x["infer_rss_peak_bytes"] for x in rs])) / 1048576.0
            summary.append({
                "dataset": ds,
                "category": cat,
                "model": mdl,
                "precision": rs[0].get("precision", "fp16"),
                "trials": n,
                "backend": rs[0]["backend"],
                "artifact_kib": float(np.mean([x["artifact_bytes"] for x in rs])) / 1024.0,
                "encoder_vram_mib": float(np.mean([x["encoder_vram_bytes"] for x in rs])) / 1048576.0,
                "head_or_bank_vram_mib": float(np.mean([x["head_or_bank_vram_bytes"] for x in rs])) / 1048576.0,
                "fwd_p50_ms_mean": float(np.mean(fwd_p50s)),
                "fwd_p50_ms_sd": fwd_sd,
                "fwd_p50_ci95_hw_ms": float(t_crit * fwd_sd / np.sqrt(n)) if n > 1 else 0.0,
                "fwd_p95_ms_mean": float(np.mean([x["fwd_p95_ms"] for x in rs])),
                "fwd_mean_ms": float(np.mean([x["fwd_mean_ms"] for x in rs])),
                "fwd_throughput_ips_mean": float(np.mean([x["fwd_throughput_ips"] for x in rs])),
                "fwd_vram_peak_mib_mean": float(np.mean([x["fwd_vram_peak_bytes"] for x in rs])) / 1048576.0,
                "fwd_vram_peak_mib_max": float(np.max([x["fwd_vram_peak_bytes"] for x in rs])) / 1048576.0,
                "e2e_p50_ms_mean": float(np.mean(e2e_p50s)),
                "e2e_p50_ms_sd": e2e_sd,
                "e2e_p95_ms_mean": float(np.mean([x["e2e_p95_ms"] for x in rs])),
                "e2e_throughput_ips_mean": float(np.mean([x["e2e_throughput_ips"] for x in rs])),
                "infer_rss_peak_mib_mean": rss_mib,
                "infer_rss_peak_gib_mean": rss_mib / 1024.0,
            })

        fields = [
            "dataset", "category", "model", "precision", "trials", "backend", "artifact_kib",
            "encoder_vram_mib", "head_or_bank_vram_mib",
            "fwd_p50_ms_mean", "fwd_p50_ms_sd", "fwd_p50_ci95_hw_ms",
            "fwd_p95_ms_mean", "fwd_mean_ms", "fwd_throughput_ips_mean",
            "fwd_vram_peak_mib_mean", "fwd_vram_peak_mib_max",
            "e2e_p50_ms_mean", "e2e_p50_ms_sd", "e2e_p95_ms_mean", "e2e_throughput_ips_mean",
            "infer_rss_peak_mib_mean", "infer_rss_peak_gib_mean",
        ]
        with (OUT_DIR / "resource_profile_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summary)

    # Preserve legacy mixed-precision end-to-end profile archive under an explicit filename
    if PROF_LEGACY_DIR.exists():
        leg_rows = [load_json(p) for p in sorted(PROF_LEGACY_DIR.glob("*.json"))]
        leg_grouped = {}
        for r in leg_rows:
            leg_grouped.setdefault((r["dataset"], r["category"], r["model"]), []).append(r)
        leg_summary = []
        for (ds, cat, mdl), rs in sorted(leg_grouped.items()):
            leg_summary.append({
                "dataset": ds,
                "category": cat,
                "model": mdl,
                "trials": len(rs),
                "backend": rs[0]["backend"],
                "artifact_kib": float(np.mean([x["artifact_bytes"] for x in rs])) / 1024.0,
                "encoder_vram_mib": float(np.mean([x["encoder_vram_bytes"] for x in rs])) / 1048576.0,
                "head_or_bank_vram_mib": float(np.mean([x["head_or_bank_vram_bytes"] for x in rs])) / 1048576.0,
                "p50_ms": float(np.median([x["p50_ms"] for x in rs])),
                "p95_ms": float(np.median([x["p95_ms"] for x in rs])),
                "throughput_ips": float(np.mean([x["throughput_ips"] for x in rs])),
                "infer_vram_peak_mib": float(np.max([x["infer_vram_peak_bytes"] for x in rs])) / 1048576.0,
                "infer_rss_peak_mib": float(np.max([x["infer_rss_peak_bytes"] for x in rs])) / 1048576.0,
            })
        leg_fields = [
            "dataset", "category", "model", "trials", "backend", "artifact_kib",
            "encoder_vram_mib", "head_or_bank_vram_mib", "p50_ms", "p95_ms",
            "throughput_ips", "infer_vram_peak_mib", "infer_rss_peak_mib",
        ]
        with (OUT_DIR / "resource_profile_legacy_mixed_precision.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=leg_fields)
            w.writeheader()
            w.writerows(leg_summary)


def build_hybrid_head_to_head(
    mv_ms_rows: list[dict],
    visa_ms_rows: list[dict],
    kol_ms_rows: list[dict],
    mvtec_vecs_ms: dict,
    mvtec_vecs_s0: dict,
    visa_vecs_ms: dict,
    visa_vecs_s0: dict,
) -> None:
    """Compute HAC vs CFC stats with explicit test labels (fixes Issue H)."""
    h1, h2 = "hybrid-agreement-compact", "compact__fine-context"
    rows_out = []

    def macro_by_seed(raw_rows: list[dict], mdl: str, expected_n: int, m_key: str) -> np.ndarray:
        by_s = {}
        for r in raw_rows:
            if r["model"] == mdl:
                by_s.setdefault(int(r["seed"]), []).append(r[m_key])
        return np.array([float(np.mean(by_s[s])) * 100.0 for s in sorted(by_s) if len(by_s[s]) == expected_n], dtype=np.float64)

    for ds_name, raw_rows, n_expected in (
        ("mvtec_ad", mv_ms_rows, 15),
        ("visa", visa_ms_rows, 12),
        ("kolektor_sdd2", kol_ms_rows, 1),
    ):
        for m_key in HEADLINE_METRICS_4:
            x1 = macro_by_seed(raw_rows, h1, n_expected, m_key)
            x2 = macro_by_seed(raw_rows, h2, n_expected, m_key)
            if len(x1) != 5 or len(x2) != 5:
                continue
            welch = stats.ttest_ind(x1, x2, equal_var=False)
            mwu = stats.mannwhitneyu(x1, x2, alternative="two-sided")
            rows_out.append({
                "test_type": "macro_5seed",
                "dataset_scope": ds_name,
                "metric": m_key,
                "n": 5,
                "hac_mean_pct": float(np.mean(x1)),
                "hac_sd_pp": float(np.std(x1, ddof=1)),
                "cfc_mean_pct": float(np.mean(x2)),
                "cfc_sd_pp": float(np.std(x2, ddof=1)),
                "diff_pp": float(np.mean(x1) - np.mean(x2)),
                "ci95_lo_pp": "",
                "ci95_hi_pp": "",
                "primary_test": "welch_t_two_sided",
                "primary_p": float(welch.pvalue),
                "secondary_test": "mannwhitney_u_two_sided",
                "secondary_p": float(mwu.pvalue),
            })

    comb_ms = {
        mdl: {mk: np.concatenate([mvtec_vecs_ms[mdl][mk], visa_vecs_ms[mdl][mk]]) for mk in HEADLINE_METRICS_4}
        for mdl in (h1, h2)
    }
    comb_s0 = {
        mdl: {mk: np.concatenate([mvtec_vecs_s0[mdl][mk], visa_vecs_s0[mdl][mk]]) for mk in HEADLINE_METRICS_4}
        for mdl in (h1, h2)
    }
    rng = np.random.default_rng(0)
    for test_label, vecs_map in (
        ("paired_cat_5seed", [("mvtec_ad", mvtec_vecs_ms), ("visa", visa_vecs_ms), ("combined_27classes", comb_ms)]),
        ("paired_cat_seed0", [("mvtec_ad", mvtec_vecs_s0), ("visa", visa_vecs_s0), ("combined_27classes", comb_s0)]),
    ):
        for sc_name, vmap in vecs_map:
            for m_key in HEADLINE_METRICS_4:
                a_vec = vmap[h1][m_key]
                b_vec = vmap[h2][m_key]
                st = paired_stats(a_vec, b_vec, rng, EXPLORATORY_NONINF_MARGIN_PP[m_key])
                paired_t_p = float(stats.ttest_rel(a_vec, b_vec).pvalue)
                rows_out.append({
                    "test_type": test_label,
                    "dataset_scope": sc_name,
                    "metric": m_key,
                    "n": st["n_classes"],
                    "hac_mean_pct": float(np.mean(a_vec) * 100.0),
                    "hac_sd_pp": float(np.std(a_vec, ddof=1) * 100.0),
                    "cfc_mean_pct": float(np.mean(b_vec) * 100.0),
                    "cfc_sd_pp": float(np.std(b_vec, ddof=1) * 100.0),
                    "diff_pp": st["mean_diff_pp"],
                    "ci95_lo_pp": st["boot_ci95_lo_pp"],
                    "ci95_hi_pp": st["boot_ci95_hi_pp"],
                    "primary_test": "wilcoxon_two_sided",
                    "primary_p": st["wilcoxon_p"],
                    "secondary_test": "paired_t_two_sided",
                    "secondary_p": paired_t_p,
                })

    fields = [
        "test_type", "dataset_scope", "metric", "n",
        "hac_mean_pct", "hac_sd_pp", "cfc_mean_pct", "cfc_sd_pp",
        "diff_pp", "ci95_lo_pp", "ci95_hi_pp",
        "primary_test", "primary_p", "secondary_test", "secondary_p",
    ]
    with (OUT_DIR / "hybrid_head_to_head_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)


def main():
    sub_fp16_map = load_subspacead_fp16_map()

    # 1. MVTec AD (15 classes x 5 seeds)
    mv_ms_path = MS_DIR / "mvtec_hybrids_5seeds.json"
    mv_ms_rows = tag_hybrid_family(load_json(mv_ms_path)) if mv_ms_path.exists() else []
    legacy_all = load_json(HARM_DIR / "mvtec_legacy_4metrics.json")
    ms_models = {r["model"] for r in mv_ms_rows}
    extra_mv = []
    for r in legacy_all:
        if r["model"] in ms_models:
            continue
        if int(r.get("seed", 0)) in (0, 42):
            item = dict(r)
            item["family"] = "team_legacy_4m"
            extra_mv.append(item)
    cg_all = load_json(HARM_DIR / "mvtec_cgmix_10metrics.json")
    for r in cg_all:
        if r["model"] not in ms_models and int(r.get("seed", 0)) == 0:
            item = dict(r)
            item["family"] = "team_cgmix"
            extra_mv.append(item)

    ms_sub_mv = collect_multiscale_rows("mvtec_ad", MVTEC_CATEGORIES)
    mvtec_vecs_ms, mvtec_vecs_s0 = build_multiclass_tables(
        "mvtec_ad", MVTEC_CATEGORIES, mv_ms_rows + ms_sub_mv, extra_mv,
        OUT_DIR / "mvtec_per_category.csv", OUT_DIR / "mvtec_macro_summary.csv",
        sub_fp16_map,
    )

    # 2. VisA (12 classes x 5 seeds)
    visa_ms_path = MS_DIR / "visa_hybrids_5seeds.json"
    visa_ms_rows = tag_hybrid_family(load_json(visa_ms_path)) if visa_ms_path.exists() else []
    ms_sub_visa = collect_multiscale_rows("visa", VISA_CATEGORIES)
    visa_vecs_ms, visa_vecs_s0 = build_multiclass_tables(
        "visa", VISA_CATEGORIES, visa_ms_rows + ms_sub_visa, [],
        OUT_DIR / "visa_per_category.csv", OUT_DIR / "visa_macro_summary.csv",
        sub_fp16_map,
    )

    # 3. BTAD (3 classes x 5 seeds)
    btad_ms_path = MS_DIR / "btad_hybrids_5seeds.json"
    btad_ms_rows = tag_hybrid_family(load_json(btad_ms_path)) if btad_ms_path.exists() else []
    ms_sub_btad = collect_multiscale_rows("btad", BTAD_CATEGORIES)
    if btad_ms_rows or ms_sub_btad or (TF_DIR / "btad").exists() or (TR_DIR / "btad").exists():
        build_multiclass_tables(
            "btad", BTAD_CATEGORIES, btad_ms_rows + ms_sub_btad, [],
            OUT_DIR / "btad_per_category.csv", OUT_DIR / "btad_macro_summary.csv",
            sub_fp16_map,
        )

    # 4. KolektorSDD2 & Resource Profiles
    kol_ms_path = MS_DIR / "kolektor_sdd2_hybrids_5seeds.json"
    kol_ms_rows = tag_hybrid_family(load_json(kol_ms_path)) if kol_ms_path.exists() else []
    build_kolektor_table(sub_fp16_map)
    build_resource_tables()
    build_hybrid_head_to_head(
        mv_ms_rows, visa_ms_rows, kol_ms_rows,
        mvtec_vecs_ms, mvtec_vecs_s0, visa_vecs_ms, visa_vecs_s0,
    )

    # 4. Paired significance: 5seed_mean_vs_seed0 AND symmetric seed0_vs_seed0 + Holm + one-sided NI
    def concat_27(v1: dict, v2: dict) -> dict:
        comb = {}
        for mdl in set(v1) & set(v2):
            comb[mdl] = {}
            for m_key in METRICS_10:
                if m_key in v1[mdl] and m_key in v2[mdl]:
                    comb[mdl][m_key] = np.concatenate([v1[mdl][m_key], v2[mdl][m_key]])
        return comb

    scopes = [
        ("5seed_mean_vs_seed0", "mvtec_ad", mvtec_vecs_ms),
        ("5seed_mean_vs_seed0", "visa", visa_vecs_ms),
        ("5seed_mean_vs_seed0", "combined_27classes", concat_27(mvtec_vecs_ms, visa_vecs_ms)),
        ("seed0_vs_seed0", "mvtec_ad", mvtec_vecs_s0),
        ("seed0_vs_seed0", "visa", visa_vecs_s0),
        ("seed0_vs_seed0", "combined_27classes", concat_27(mvtec_vecs_s0, visa_vecs_s0)),
    ]
    key_metrics = ["image_auroc", "image_ap", "small_aupro_05", "aupro_05", "aupro_30", "pixel_auroc", "pixel_ap"]
    rng = np.random.default_rng(0)
    sig_rows = []
    for cmp_mode, scope_name, vec_map in scopes:
        if not vec_map:
            continue
        for h_mdl in HYBRIDS_6:
            if h_mdl not in vec_map:
                continue
            for s_mdl in SOTA_10:
                if s_mdl not in vec_map:
                    continue
                for m_key in key_metrics:
                    if m_key not in vec_map[h_mdl] or m_key not in vec_map[s_mdl]:
                        continue
                    a = vec_map[h_mdl][m_key]
                    b = vec_map[s_mdl][m_key]
                    st = paired_stats(a, b, rng, margin_pp=EXPLORATORY_NONINF_MARGIN_PP[m_key])
                    sig_rows.append({
                        "comparison_mode": cmp_mode,
                        "dataset_scope": scope_name,
                        "hybrid_model": h_mdl,
                        "competitor_model": s_mdl,
                        "metric": m_key,
                        "hybrid_mean_pct": float(np.mean(a) * 100.0),
                        "competitor_mean_pct": float(np.mean(b) * 100.0),
                        "holm_p_10sota": "",
                        "holm_p_40headline": "",
                        **st,
                    })

    grp_10: dict[tuple[str, str, str, str], list[int]] = {}
    grp_40: dict[tuple[str, str, str], list[int]] = {}
    for idx, r in enumerate(sig_rows):
        grp_10.setdefault((r["comparison_mode"], r["dataset_scope"], r["hybrid_model"], r["metric"]), []).append(idx)
        if r["metric"] in HEADLINE_METRICS_4:
            grp_40.setdefault((r["comparison_mode"], r["dataset_scope"], r["hybrid_model"]), []).append(idx)

    for indices in grp_10.values():
        adj = holm_adjust([sig_rows[i]["wilcoxon_p"] for i in indices])
        for i, p_adj in zip(indices, adj, strict=True):
            sig_rows[i]["holm_p_10sota"] = p_adj

    for indices in grp_40.values():
        adj = holm_adjust([sig_rows[i]["wilcoxon_p"] for i in indices])
        for i, p_adj in zip(indices, adj, strict=True):
            sig_rows[i]["holm_p_40headline"] = p_adj

    sig_fields = [
        "comparison_mode", "dataset_scope", "hybrid_model", "competitor_model", "metric",
        "hybrid_mean_pct", "competitor_mean_pct",
        "n_classes", "mean_diff_pp", "sd_diff_pp",
        "t_ci95_lo_pp", "t_ci95_hi_pp", "ci90_lo_pp", "ci90_hi_pp",
        "boot_ci95_lo_pp", "boot_ci95_hi_pp",
        "wilcoxon_stat", "wilcoxon_p", "holm_p_10sota", "holm_p_40headline",
        "exploratory_noninf_margin_pp", "one_sided_noninf_t_p", "wilcoxon_noninf_p", "noninf_t_pass_05",
        "wins", "ties", "losses",
    ]
    with (OUT_DIR / "paired_significance_vs_hybrids.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sig_fields)
        w.writeheader()
        for r in sig_rows:
            w.writerow(r)

    print("Saved outputs:")
    for name in (
        "mvtec_per_category.csv",
        "mvtec_macro_summary.csv",
        "visa_per_category.csv",
        "visa_macro_summary.csv",
        "btad_per_category.csv",
        "btad_macro_summary.csv",
        "kolektor_summary.csv",
        "resource_profile_summary.csv",
        "resource_profile_legacy_mixed_precision.csv",
        "paired_significance_vs_hybrids.csv",
        "hybrid_head_to_head_stats.csv",
        "small_region_area_audit.csv",
    ):
        p = OUT_DIR / name
        if p.exists():
            print(f"  - {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
