"""Stage 8 baseline package: statistics, byte accounting, scoring parity and end-to-end smoke (CPU)."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sc203_bplus.baselines import stats as bstats
from sc203_bplus.runners import stage8_baselines as s8
from sc203_bplus.subspace_codec import (
    SubspaceCodecConfig,
    encode_class_bank,
    fit_pca_spectrum,
    load_class_bank,
    score_multiscale_bank,
    score_single_scale_tokens,
)


# ---------------------------------------------------------------- statistics

def test_bca_matches_percentile_for_symmetric_data_and_covers_theta():
    rng = np.random.default_rng(0)
    d = [rng.normal(1.0, 0.5, 15), rng.normal(1.0, 0.5, 12)]
    out = bstats.stratified_bca_ci(d, n_boot=4000, seed=1)
    assert out["method"] == "bca"
    assert out["ci_low_pp"] < out["theta_pp"] < out["ci_high_pp"]
    assert abs(out["ci_low_pp"] - out["pct_ci_low_pp"]) < 0.08
    assert abs(out["theta_pp"] - (0.5 * d[0].mean() + 0.5 * d[1].mean())) < 1e-12


def test_stratified_acceleration_reduces_to_classic_jackknife_for_one_stratum():
    d = np.random.default_rng(3).gamma(2.0, 1.0, 17)
    jk = np.array([np.delete(d, i).mean() for i in range(d.size)])
    diff = jk.mean() - jk
    classic = np.sum(diff ** 3) / (6.0 * np.sum(diff ** 2) ** 1.5)
    assert bstats.stratified_acceleration([d], [1.0]) == pytest.approx(classic, rel=1e-10)


def test_bca_degenerate_falls_back_to_percentile():
    out = bstats.stratified_bca_ci([np.full(15, 0.3), np.full(12, 0.3)], n_boot=500)
    assert out["method"] == "percentile_fallback"
    assert out["ci_low_pp"] == pytest.approx(0.3) and out["ci_high_pp"] == pytest.approx(0.3)


def test_bca_strata_are_resampled_independently():
    # MVTec deltas all +2, VisA all 0 -> macro is exactly 1.0 in every replicate
    out = bstats.stratified_bca_ci([np.full(15, 2.0), np.zeros(12)], n_boot=300)
    assert out["ci_low_pp"] == pytest.approx(1.0) and out["ci_high_pp"] == pytest.approx(1.0)


def test_sign_flip_p_values():
    assert bstats.stratified_sign_flip_p([np.zeros(15), np.zeros(12)], n_flip=200) == pytest.approx(1.0)
    p = bstats.stratified_sign_flip_p([np.full(15, 1.0), np.full(12, 1.0)], n_flip=2000)
    assert p < 0.01


def test_win_tie_loss_and_verdicts():
    assert bstats.win_tie_loss(np.array([0.6, 0.5, -0.5, -0.51, 0.0])) == (1, 3, 1)
    assert bstats.verdict_from_ci(0.51, 1.0) == "WIN"
    assert bstats.verdict_from_ci(-1.0, -0.51) == "LOSS"
    assert bstats.verdict_from_ci(-0.5, 0.5) == "EQUIV"
    assert bstats.verdict_from_ci(-0.501, 0.2) == "INCONCLUSIVE"


# ---------------------------------------------------------------- bytes & scoring

def _toks(n, grid, dim, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, grid * grid, dim, generator=g) * torch.linspace(1.5, 0.02, dim)).to(torch.float16)


def test_pack_container_counts_every_byte():
    a = np.zeros((10, 3), np.int8)
    b = np.zeros(7, np.float16)
    pay = s8.pack_container("x", {"a": a, "b": b})
    hlen = int.from_bytes(pay[4:8], "little")
    assert len(pay) == 8 + hlen + a.nbytes + b.nbytes


def test_fuse_raw_maps_equals_locked_multiscale_scoring():
    b = [_toks(6, 4, 32, 1), _toks(6, 8, 32, 2)]
    t = [_toks(3, 4, 32, 3), _toks(3, 8, 32, 4)]
    spectra = [fit_pca_spectrum(x) for x in b]
    enc = encode_class_bank(spectra, SubspaceCodecConfig(codec="int8"))
    ld = load_class_bank(enc["payload"], torch.device("cpu"), compute_diagnostics=False)
    ref_s, ref_m = score_multiscale_bank(t, ld, torch.device("cpu"))
    raws = [score_single_scale_tokens(x, h, torch.device("cpu")) for x, h in zip(t, ld["heads"])]
    s, m = s8.fuse_raw_maps(raws, s8.FUSION_WEIGHTS)
    assert torch.equal(m, ref_m) and torch.equal(s, ref_s)


def test_mean_only_score_is_squared_distance_to_fp16_mean():
    b = _toks(4, 4, 16, 5)
    mu16 = b.float().reshape(-1, 16).mean(0).to(torch.float16)
    _, fns = s8.arm_mean_only([mu16])
    x = torch.randn(9, 16)
    assert torch.allclose(fns[0](x), (x - mu16.float()).square().sum(-1))


def test_lw_minor_weights_preserve_normal_energy():
    sp = fit_pca_spectrum(_toks(10, 4, 24, 6))
    m = sp.k_minor
    w = s8.lw_minor_weights(sp, m).astype(np.float64)
    lam = sp.evals[sp.dim - m :].numpy()
    assert (w * lam).sum() == pytest.approx(lam.sum(), rel=2e-3)
    assert np.all(np.diff(w) >= -1e-3 * w.max())  # smaller eigenvalue -> larger weight


def test_nn_dist_matches_brute_force_and_coreset_is_valid():
    g = torch.Generator().manual_seed(7)
    x, bank = torch.randn(50, 12, generator=g), torch.randn(30, 12, generator=g)
    ref = torch.cdist(x, bank).min(dim=1).values
    assert torch.allclose(s8.nn_dist(x, bank, row_chunk=7, bank_chunk=4), ref, atol=1e-4)
    idx = s8.jl_greedy_coreset_indices(torch.randn(200, 12, generator=g), 20, device=torch.device("cpu"), seed=1, d_proj=8)
    assert len(idx) == len(set(idx.tolist())) == 20


def test_kmeans_budget_never_exceeds_cap():
    ks = s8.kmeans_k_for_budget([768, 768], 64 * 1024)
    arrays = {}
    for i, k in enumerate(ks):
        arrays[f"q_{i}"] = np.zeros((768, k), np.int8)
        arrays[f"s_{i}"] = np.zeros(k, np.float16)
    assert len(s8.pack_container("kmeans_knn", arrays)) <= 64 * 1024
    assert sum(ks) >= 80  # ~42 centroids per scale at 64 KiB


def test_ledoit_wolf_shrinkage_in_unit_interval():
    b = _toks(20, 4, 16, 8)
    from sc203_bplus.runners.stage7_v3_optim import compute_build_cov_f64

    mu, cov = compute_build_cov_f64(b)
    rho = s8.ledoit_wolf_shrinkage(b, mu, cov, device=torch.device("cpu"))
    assert 0.0 <= rho <= 1.0


def test_gpu_tier_output_folders_never_mix():
    assert s8.stage8_out_dirname("L4") == "stage8_baselines"
    assert s8.stage8_out_dirname("T4") == "stage8_baselines_t4"
    assert s8.stage8_out_dirname("OTHER") == "stage8_baselines_other"
    assert set(s8.SUPPORTED_TIERS) == {"L4", "T4"}


# ---------------------------------------------------------------- end-to-end

def test_smoke_all_arms_under_cap_finite_and_bootstrap_complete():
    rep = s8.run_smoke(n_boot=100)
    assert rep["over_cap"] == 0 and rep["non_finite"] == 0
    assert rep["n_reference_rows"] == 6  # same-run re-score of published arms (cross-GPU drift check)
    assert rep["n_contrasts"] == len(s8.B14_CONTRASTS)
    for needed in ("mean_only@fixed", "maha_lw@fixed", "top_S2@64k", "kmeans_knn@64k", "lw_minor@64k",
                   "S2_784only@64k", "coreset1pct_knn@fixed", "s14_S2_gptq4@64k", "S2_gptq4@16k"):
        assert needed in rep["methods"]


def test_tier0_merges_stage8_rows_and_keeps_published_parity(tmp_path):
    pytest.importorskip("matplotlib")
    from sc203_bplus.baselines import tier0_tables_figs as t0

    if not (t0.DEFAULT_RESULTS / "stage1_h1_h2.csv").is_file():
        pytest.skip("result CSVs are not shipped in the Colab bundle (run in the repo checkout)")
    s8_dir = tmp_path / "raw_csv" / "stage8_baselines_t4"  # T4 run: isolated folder, auto-discovered
    s8_dir.mkdir(parents=True)
    (s8_dir / "stage8_meta_b14.json").write_text('{"runtime": {"gpu_tier": "T4"}}', encoding="utf-8")
    src = pd.read_csv(t0.DEFAULT_RESULTS / "stage7_v3_optim" / "dev27" / "stage7_dev27_per_cat.csv")
    ref = src[(src["arm"] == "S2") & (src["budget"] == "64k")].copy()
    ref["method"], ref["budget"] = "S2_gptq4", "64k"
    ref["aupro_05_pct"] = ref["aupro_05_pct"] + 0.01  # simulated cross-GPU drift
    ref.to_csv(s8_dir / "stage8_reference_rows.csv", index=False)
    fake = src[(src["arm"] == "C0") & (src["budget"] == "64k")].copy()
    fake["method"], fake["budget"], fake["seed"], fake["arch"] = "top_S2", "64k", 0, "b14"
    s14 = pd.read_csv(t0.DEFAULT_RESULTS / "stage3_s14.csv")
    dup = s14[s14["model"] == "adaptive_int8_full"].copy()
    dup["method"], dup["budget"], dup["seed"], dup["arch"] = "s14_Bplus_int8", "full", 0, "s14"
    pd.concat([fake, dup], ignore_index=True).to_csv(s8_dir / "stage8_dev27_per_cat.csv", index=False)
    checks = t0.main(["--out", str(tmp_path), "--n-boot", "200"])
    assert checks["stage8_rows"] == len(fake)  # the S/14 duplicates are dropped (Stage 3 stays canonical)
    assert checks["stage8_gpu_tier"] == "T4" and checks["stage8_dir"] == "stage8_baselines_t4"
    drift = checks["cross_gpu_reference_drift"]["S2_gptq4@64k"]
    assert drift["n_classes"] == 27 and drift["max_abs_pp"] == pytest.approx(0.01, abs=1e-9)
    assert "CROSS-GPU" in (tmp_path / "tables" / "table1_dev27_main.md").read_text(encoding="utf-8")
    assert checks["stage8_vs_published_duplicate_rows"] == len(dup)
    assert checks["stage8_vs_published_max_abs_aupro_diff_pp"] == 0.0
    lit = pd.read_csv(tmp_path / "tables" / "table1b_literature_mvtec15.csv")
    assert lit.iloc[:, 0].str.contains("Amazon FP32 10%").any()  # guards the UTF-8 '·' match
    assert "top_S2" not in checks["pending_gpu_arms"]
    assert checks["published_parity_max_abs_diff"] < 0.01
    assert checks["stage7_vs_stage1_max_abs_aupro_diff_pp"] == 0.0
    t1 = pd.read_csv(tmp_path / "tables" / "table1_dev27_main.csv")
    row = t1[(t1["Method"] == "Top + S2 (fair top)") & (t1["Budget"] == "64k")].iloc[0]
    assert row["Raw KiB (unw27)"] != "pending"
    c0 = t1[(t1["Method"] == "SC203 v3 C0 (2D-DCT INT4)") & (t1["Budget"] == "full")].iloc[0]
    assert c0["Δ vs FP16 [img CI] verdict"].endswith("INCONCLUSIVE")  # -0.5006 must not round into EQUIV


# ---------------------------------------------------------------- local / RTX 5050 support

def test_stage8_out_dirname_with_labels():
    assert s8.stage8_out_dirname("L4", "rtx5050") == "stage8_baselines"
    assert s8.stage8_out_dirname("T4", "rtx5050") == "stage8_baselines_t4"
    assert s8.stage8_out_dirname("OTHER", "rtx5050") == "stage8_baselines_rtx5050"
    assert s8.stage8_out_dirname("OTHER", "RTX 5050! /Laptop") == "stage8_baselines_rtx5050laptop"
    assert s8.stage8_out_dirname("OTHER", "rtx_5050") == "stage8_baselines_rtx_5050"
    assert s8.stage8_out_dirname("OTHER", "---") == "stage8_baselines_other"
    assert s8.stage8_out_dirname("OTHER", None) == "stage8_baselines_other"


def test_arms_validation_accepts_valid_and_rejects_invalid(capsys):
    assert s8.parse_arms(None, "b14") is None
    assert s8.parse_arms(["mean_only", "top_S2"], "b14") == {"mean_only", "top_S2"}
    assert s8.parse_arms(["mean_only,diag_gauss"], "b14") == {"mean_only", "diag_gauss"}
    assert s8.parse_arms(["s14_S2_gptq4"], "s14") == {"s14_S2_gptq4"}
    with pytest.raises(ValueError) as exc:
        s8.parse_arms(["mean_only", "bogus_arm"], "b14")
    assert "bogus_arm" in str(exc.value)
    assert "mean_only" in str(exc.value) and "top_S2" in str(exc.value)
    with pytest.raises(ValueError) as exc14:
        s8.parse_arms(["mean_only"], "s14")
    assert "s14_S2_gptq4" in str(exc14.value)
    with pytest.raises(SystemExit):
        s8.main(["--arms", "not_a_method"])
    err = capsys.readouterr().err
    assert "not_a_method" in err and "mean_only" in err


def test_arms_subset_drops_skipped_contrasts_and_keeps_references():
    b_toks, t_toks, labels, masks, vl = s8.synthetic_category(11, dim=32, n_build=8, n_test=6)
    selected = s8.parse_arms(["mean_only", "diag_gauss"], "b14")
    all_contrasts = s8.contrasts_from_pairs(s8.B14_CONTRASTS)
    kept = s8.filter_contrasts(all_contrasts, selected)
    kept_names = {c["name"] for c in kept}
    assert kept_names == {
        "S8_S2_gptq4_64k_vs_mean_only_fixed",
        "S8_S2_gptq4_64k_vs_diag_gauss_fixed",
        "S8_S2_gptq4_64k_vs_top_fp16_full",
    }
    keep_tags = {c["tag_a"] for c in kept} | {c["tag_b"] for c in kept}
    res = s8.run_arms_on_tokens(
        b_toks, t_toks, labels, masks, vl, torch.device("cpu"),
        arms=selected, keep_maps_for=keep_tags,
        nn_row_chunk=4096, nn_bank_chunk=8192, score_batch=16, knn_score_batch=8, bank_score_batch=16,
    )
    assert {r["method"] for r in res["rows"]} == {"mean_only", "diag_gauss"}
    assert {(r["method"], r["budget"]) for r in res["reference_rows"]} == {
        ("top_fp16", "full"), ("S2_gptq4", "64k"), ("S2_gptq4", "full"),
    }
    assert keep_tags <= set(res["maps_by_tag"])
    boot = s8.compute_category_bootstrap_vectors(
        "mvtec_ad", "syn", masks, labels, res["maps_by_tag"], kept,
        valid_loc=vl, image_ids=[f"img{i}" for i in range(len(labels))], n_resamples=50,
    )
    assert set(boot["deltas"]) == kept_names
    # An arm required by keep_maps_for is still computed even if omitted from arms
    res2 = s8.run_arms_on_tokens(
        b_toks, t_toks, labels, masks, vl, torch.device("cpu"),
        arms=["mean_only"], keep_maps_for={"S2_gptq4_64k", "diag_gauss_fixed"},
    )
    assert "diag_gauss_fixed" in res2["maps_by_tag"]
    assert {r["method"] for r in res2["rows"]} == {"mean_only", "diag_gauss"}


def _load_run_stage8_local():
    script = Path(s8.__file__).resolve().parents[1] / "notebooks" / "run_stage8_local.py"
    if not script.is_file():
        pytest.skip("notebooks/run_stage8_local.py is not shipped in the Colab bundle (run in the repo checkout)")
    return importlib.import_module("sc203_bplus.notebooks.run_stage8_local")


def test_gpu_label_from_name_and_build_runner_cmd():
    rl = _load_run_stage8_local()
    assert rl.gpu_label_from_name("NVIDIA GeForce RTX 5050 Laptop GPU") == "rtx5050"
    assert rl.gpu_label_from_name("NVIDIA GeForce RTX 4090") == "rtx4090"
    assert rl.gpu_label_from_name("Tesla T4") == "t4"
    assert rl.gpu_label_from_name("") == "other"

    args = rl.build_parser().parse_args([
        "--datasets-dir", r"D:\sc203_datasets",
        "--work-dir", r"D:\sc203_work",
        "--arch", "b14",
        "--bootstrap", "5000",
        "--gpu-label", "rtx5050",
        "--only", "mvtec_ad/bottle",
        "--arms", "mean_only", "top_S2",
    ])
    paths = {
        "datasets_dir": Path(r"D:\sc203_datasets"),
        "manifests_dir": Path(r"D:\sc203_work\work_123456789abc\manifests"),
        "out_dir": Path(r"D:\repo\raw_csv\stage8_baselines_rtx5050"),
    }
    cmd = rl.build_runner_cmd(args, paths)
    assert "-m" in cmd and "sc203_bplus.runners.stage8_baselines" in cmd
    assert cmd[cmd.index("--arch") + 1] == "b14"
    assert cmd[cmd.index("--datasets-dir") + 1] == str(paths["datasets_dir"])
    assert cmd[cmd.index("--manifests-dir") + 1] == str(paths["manifests_dir"])
    assert cmd[cmd.index("--out-dir") + 1] == str(paths["out_dir"])
    assert "--allow-unsupported-device" in cmd
    assert "--low-vram" in cmd
    assert cmd[cmd.index("--gpu-label") + 1] == "rtx5050"
    assert cmd[cmd.index("--bootstrap") + 1] == "5000"
    assert cmd[cmd.index("--only") + 1] == "mvtec_ad/bottle"
    assert cmd[cmd.index("--arms") + 1 : cmd.index("--arms") + 3] == ["mean_only", "top_S2"]


def test_tier0_discovers_stage8_baselines_rtx5050_folder(tmp_path):
    from sc203_bplus.baselines import tier0_tables_figs as t0

    raw_csv = tmp_path / "raw_csv"
    rtx_dir = raw_csv / "stage8_baselines_rtx5050"
    rtx_dir.mkdir(parents=True)
    (rtx_dir / "stage8_dev27_per_cat.csv").write_text("dataset,category,method,budget\n", encoding="utf-8")
    (rtx_dir / "stage8_meta_b14.json").write_text(
        '{"runtime": {"gpu_tier": "OTHER", "gpu_name": "NVIDIA GeForce RTX 5050 Laptop GPU"}}',
        encoding="utf-8",
    )
    found, tier, gpu_name = t0.resolve_stage8_dir(tmp_path, None)
    assert found == rtx_dir
    assert tier == "OTHER"
    assert gpu_name == "NVIDIA GeForce RTX 5050 Laptop GPU"

    # Priority check: other folders sorted by name < T4 < L4 canonical
    a100_dir = raw_csv / "stage8_baselines_a100"
    a100_dir.mkdir()
    (a100_dir / "stage8_dev27_per_cat.csv").write_text("dataset,category,method,budget\n", encoding="utf-8")
    assert t0.resolve_stage8_dir(tmp_path, None)[0] == a100_dir

    t4_dir = raw_csv / "stage8_baselines_t4"
    t4_dir.mkdir()
    (t4_dir / "stage8_dev27_per_cat.csv").write_text("dataset,category,method,budget\n", encoding="utf-8")
    assert t0.resolve_stage8_dir(tmp_path, None)[0] == t4_dir

    l4_dir = raw_csv / "stage8_baselines"
    l4_dir.mkdir()
    (l4_dir / "stage8_dev27_per_cat.csv").write_text("dataset,category,method,budget\n", encoding="utf-8")
    assert t0.resolve_stage8_dir(tmp_path, None)[0] == l4_dir

    if (t0.DEFAULT_RESULTS / "stage1_h1_h2.csv").is_file() and importlib.util.find_spec("matplotlib") is not None:
        out2 = tmp_path / "full_rtx"
        s8_dir = out2 / "raw_csv" / "stage8_baselines_rtx5050"
        s8_dir.mkdir(parents=True)
        (s8_dir / "stage8_meta_b14.json").write_text(
            '{"runtime": {"gpu_tier": "OTHER", "gpu_name": "NVIDIA GeForce RTX 5050 Laptop GPU"}}',
            encoding="utf-8",
        )
        src = pd.read_csv(t0.DEFAULT_RESULTS / "stage7_v3_optim" / "dev27" / "stage7_dev27_per_cat.csv")
        fake = src[(src["arm"] == "C0") & (src["budget"] == "64k")].copy()
        fake["method"], fake["budget"], fake["seed"], fake["arch"] = "top_S2", "64k", 0, "b14"
        fake.to_csv(s8_dir / "stage8_dev27_per_cat.csv", index=False)
        checks = t0.main(["--out", str(out2), "--n-boot", "200"])
        assert checks["stage8_dir"] == "stage8_baselines_rtx5050"
        assert checks["stage8_gpu_tier"] == "OTHER"
        assert checks["stage8_gpu_name"] == "NVIDIA GeForce RTX 5050 Laptop GPU"
        md = (out2 / "tables" / "table1_dev27_main.md").read_text(encoding="utf-8")
        assert "CROSS-GPU" in md and "NVIDIA GeForce RTX 5050 Laptop GPU" in md


def test_stats_rejects_nan_inf_and_empty():
    for fn in (bstats.stratified_sign_flip_p, bstats.stratified_bca_ci):
        with pytest.raises(ValueError):
            fn([])
        with pytest.raises(ValueError):
            fn([np.array([]), np.array([1.0])])
        with pytest.raises(ValueError):
            fn([np.array([1.0, float("nan")]), np.array([0.5, 0.5])])
        with pytest.raises(ValueError):
            fn([np.array([1.0, float("inf")]), np.array([0.5, 0.5])])


def test_macro_table_rejects_incomplete_or_partial_nan_dev27():
    from sc203_bplus.baselines import tier0_tables_figs as t0

    rows = []
    # Incomplete arm: only 14 MVTec + 12 VisA classes
    for i in range(14):
        rows.append({
            "method": "incomplete_arm", "budget": "64k", "arch": "b14", "dataset": "mvtec_ad", "category": f"m{i}",
            "raw_kib": 60.0, "zip_kib": 50.0, "zstd_kib": 49.0, "lzma_kib": 48.0, "score_ms_per_img": 2.0,
            "aupro_05_pct": 80.0, "aupro_30_pct": 95.0, "small_aupro_05_pct": 79.0, "pixel_ap_pct": 55.0, "image_auroc_pct": 96.0,
        })
    for i in range(12):
        rows.append({
            "method": "incomplete_arm", "budget": "64k", "arch": "b14", "dataset": "visa", "category": f"v{i}",
            "raw_kib": 60.0, "zip_kib": 50.0, "zstd_kib": 49.0, "lzma_kib": 48.0, "score_ms_per_img": 2.0,
            "aupro_05_pct": 82.0, "aupro_30_pct": 95.0, "small_aupro_05_pct": 81.0, "pixel_ap_pct": 56.0, "image_auroc_pct": 97.0,
        })
    # Complete 15+12 arm, but with 1 NaN in aupro_05_pct
    for i in range(15):
        rows.append({
            "method": "partial_nan_arm", "budget": "64k", "arch": "b14", "dataset": "mvtec_ad", "category": f"m{i}",
            "raw_kib": 60.0, "zip_kib": 50.0, "zstd_kib": 49.0, "lzma_kib": 48.0, "score_ms_per_img": 2.0,
            "aupro_05_pct": float("nan") if i == 0 else 80.0, "aupro_30_pct": 95.0,
            "small_aupro_05_pct": 79.0, "pixel_ap_pct": 55.0, "image_auroc_pct": 96.0,
        })
    for i in range(12):
        rows.append({
            "method": "partial_nan_arm", "budget": "64k", "arch": "b14", "dataset": "visa", "category": f"v{i}",
            "raw_kib": 60.0, "zip_kib": 50.0, "zstd_kib": 49.0, "lzma_kib": 48.0, "score_ms_per_img": 2.0,
            "aupro_05_pct": 82.0, "aupro_30_pct": 95.0, "small_aupro_05_pct": 81.0, "pixel_ap_pct": 56.0, "image_auroc_pct": 97.0,
        })
    df = pd.DataFrame(rows)
    mt = t0.macro_table(df)
    assert set(mt["method"]) == {"partial_nan_arm"}
    row = mt.iloc[0]
    assert np.isnan(row["macro_aupro_05_pct"])
    assert np.isclose(row["macro_pixel_ap_pct"], 55.5)


def test_partial_arms_run_preserves_canonical_outputs(tmp_path, monkeypatch):
    import sys
    import types

    fake_features = types.ModuleType("sc203_bplus.features")
    fake_features.load_dinov2_encoder = lambda arch, device, max_block=8: object()
    monkeypatch.setitem(sys.modules, "sc203_bplus.features", fake_features)

    out_dir = tmp_path / "stage8_baselines_rtx5050"
    out_dir.mkdir(parents=True)
    canon_b14 = out_dir / "stage8_dev27_per_cat_b14.csv"
    canon_merged = out_dir / "stage8_dev27_per_cat.csv"
    canon_boot = out_dir / "stage8_dev27_bootstrap.json"
    canon_b14.write_text("dataset,category,method,budget\nmvtec_ad,bottle,S2_gptq4,64k\n", encoding="utf-8")
    canon_merged.write_text("dataset,category,method,budget\nmvtec_ad,bottle,S2_gptq4,64k\n", encoding="utf-8")
    canon_boot.write_text('{"sentinel": true}\n', encoding="utf-8")

    monkeypatch.setattr(
        s8,
        "process_category",
        lambda ds, cat, args, encoder, device, ckpt, out_dir, contrasts: {
            "dataset": ds,
            "category": cat,
            "rows": [{"dataset": ds, "category": cat, "method": "mean_only", "budget": "fixed"}],
            "lossless_rows": [],
            "reference_rows": [],
            "extras": {},
            "total_sec": 0.01,
            "boot_sha256": None,
            "boot_record": None,
        },
    )

    args = types.SimpleNamespace(
        arch="b14",
        arms=["mean_only"],
        only=None,
        allow_unsupported_device=True,
        out_dir=out_dir,
        drive_out=tmp_path,
        gpu_label="test",
        low_vram=True,
        extract_batch=2,
        datasets_dir=tmp_path,
        manifests_dir=tmp_path,
        bootstrap=100,
    )
    s8.run(args)

    # Canonical files must remain untouched; partial-arms output must live under subset/
    assert canon_b14.read_text(encoding="utf-8") == "dataset,category,method,budget\nmvtec_ad,bottle,S2_gptq4,64k\n"
    assert canon_merged.read_text(encoding="utf-8") == "dataset,category,method,budget\nmvtec_ad,bottle,S2_gptq4,64k\n"
    assert canon_boot.read_text(encoding="utf-8") == '{"sentinel": true}\n'
    subset_csv = out_dir / "subset" / "stage8_subset_per_cat_b14.csv"
    assert subset_csv.is_file()
    sub_df = pd.read_csv(subset_csv)
    assert len(sub_df) == 27
    assert set(sub_df["method"]) == {"mean_only"}


def test_build_colab_bundle_profiles_and_locked_hashes(tmp_path):
    from hashlib import sha256
    from zipfile import ZipFile

    script = Path(s8.__file__).resolve().parents[1] / "build_colab_bundle.py"
    if not script.is_file():
        pytest.skip("build_colab_bundle.py is not shipped inside the extracted Colab bundle")
    bcb = importlib.import_module("sc203_bplus.build_colab_bundle")

    # Missing lock manifest must raise hard instead of silently skipping hash checks
    with pytest.raises(RuntimeError):
        bcb._locked_core_hashes(tmp_path / "does_not_exist.json")

    locked = bcb._locked_core_hashes()
    assert len(locked) == 12

    z_default = tmp_path / "default.zip"
    bcb.build_bundle(profile="stage8c", out_zip=z_default)
    with ZipFile(z_default) as zf:
        names_default = set(zf.namelist())
        assert len(names_default) == 57
        assert "sc203_bplus/runners/stage8_baselines.py" not in names_default
        for arc, expected_sha in locked.items():
            assert sha256(zf.read(arc)).hexdigest() == expected_sha

    z_base = tmp_path / "baselines.zip"
    bcb.build_bundle(profile="stage8-baselines", out_zip=z_base)
    with ZipFile(z_base) as zf:
        names_base = set(zf.namelist())
        assert len(names_base) == 62
        assert "sc203_bplus/runners/stage8_baselines.py" in names_base
        assert "sc203_bplus/baselines/stats.py" in names_base
        assert "sc203_bplus/tests/test_stage8_baselines.py" in names_base
        for arc, expected_sha in locked.items():
            assert sha256(zf.read(arc)).hexdigest() == expected_sha
