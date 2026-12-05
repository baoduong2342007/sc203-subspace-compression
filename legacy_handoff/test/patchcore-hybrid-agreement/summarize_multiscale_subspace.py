"""Summarize 5-seed Multiscale-Subspace (S14/B14/Dual) across VisA, MVTec, Kolektor, Magnetic + figures."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
REFERENCE_DIR = ROOT.parent / 'sota-competitors-benchmark/outputs'
RESULTS_DIR = ROOT / 'reports/results'
METRICS = ('small_aupro_05', 'small_aupro_10', 'small_aupro_30', 'aupro_05', 'aupro_10', 'aupro_30',
           'pixel_auroc', 'pixel_ap', 'image_auroc', 'image_ap')


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    cur = 0.0
    for rank, idx in enumerate(order):
        cur = max(cur, float(p_values[idx]) * (m - rank))
        adj[idx] = min(1.0, cur)
    return adj.tolist()


def summarize(folder: Path, seeds: list[int], dataset: str):
    history = {}
    with (REFERENCE_DIR / f'{dataset}_per_category.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            history.setdefault(row['model'], {})[row['category']] = row
    categories = sorted(next(iter(history.values())))
    expected_cats = {'visa': 12, 'mvtec': 15, 'btad': 3}[dataset]
    if len(categories) != expected_cats or any(sorted(v) != categories for v in history.values()):
        raise ValueError('Incomplete historical leaderboard')
    new = {seed: {} for seed in seeds}
    for seed in seeds:
        for c in categories:
            sub = folder / f'seed{seed}' / c
            record = json.loads((sub / 'metrics.json').read_text())
            payload = (sub / 'bank.zip').read_bytes()
            if (seed != record['seed'] or record['category'] != c or len(payload) > 600 * 1024
                    or sha256(payload).hexdigest() != record['bank_sha256'] or len(payload) != record['bank_bytes']):
                raise ValueError(f'Invalid bank or identity for seed {seed}, {c}')
            for group in history.values():
                ref = group[c]
                if ref['manifest_sha256'] != record['manifest_sha256'] or int(ref['test_images']) != record['test_images']:
                    raise ValueError(f'Split mismatch for {c}')
            new[seed][c] = record

    def macro(group):
        return {metric: float(100 * np.mean([float(group[c][metric]) for c in categories]))
                if all(group[c][metric] != '' for c in categories) else None for metric in METRICS}

    ours = folder.name
    ranks = [dict(model=m, **macro(rows)) for m, rows in {**history, ours: new[0]}.items() if not m.startswith('multiscale-subspace')]
    ranks.insert(0, dict(model=ours, **macro(new[0])))
    ranks.sort(key=lambda r: r['small_aupro_05'], reverse=True)
    competitors_only = [r for r in ranks if not r['model'].startswith('multiscale-subspace')]
    lead = max(competitors_only, key=lambda r: r['small_aupro_05'])['model']
    per_seed = [dict(seed=seed, **macro(new[seed])) for seed in seeds]
    rows = []
    hist_comp = {m: v for m, v in history.items() if not m.startswith('multiscale-subspace')}
    for c in categories:
        best = max(hist_comp, key=lambda m: float(hist_comp[m][c]['small_aupro_05']))
        baseline = 100 * float(hist_comp[lead][c]['small_aupro_05'])
        small = 100 * new[0][c]['small_aupro_05']
        rows.append(dict(
            category=c, n=new[0][c]['test_images'], seed0_small_pro=small,
            mean_over_seeds_small_pro=np.mean([100 * new[s][c]['small_aupro_05'] for s in seeds]),
            sd_over_seeds_small_pro=np.std([100 * new[s][c]['small_aupro_05'] for s in seeds], ddof=1) if len(seeds) > 1 else 0.0,
            seed0_bank_kib=new[0][c]['bank_bytes'] / 1024,
            macro_leader_small_pro=baseline, delta_pp=small - baseline,
            best_reference=best, best_reference_small_pro=100 * float(hist_comp[best][c]['small_aupro_05']),
        ))
    delta = np.array([r['delta_pp'] for r in rows])
    rng = np.random.default_rng(20261201)
    draws = rng.choice(delta, size=(50000, len(delta)), replace=True).mean(1)
    w_p = float(stats.wilcoxon(delta, alternative='two-sided').pvalue)
    t_p = float(stats.ttest_1samp(delta, 0.0).pvalue)
    report = dict(
        dataset=dataset, folder=ours, primary_metric='small_aupro_05', comparison_model=lead,
        tested_seeds=seeds, images_unique_across_seeds=sum(r['n'] for r in rows),
        seed0_delta_pp=float(delta.mean()),
        seed0_class_bootstrap_interval_pp=np.quantile(draws, [.025, .975]).tolist(),
        wilcoxon_two_sided_p=w_p, paired_t_two_sided_p=t_p,
        wins_vs_macro_leader=int(sum(delta > 0)),
        wins_vs_best_individual_category_result=sum(r['seed0_small_pro'] > r['best_reference_small_pro'] for r in rows),
        seed0_deployment_bytes=new[0][categories[0]]['encoder_bytes'] + sum(r['bank_bytes'] for r in new[0].values()),
        max_bank_bytes=max(r['bank_bytes'] for group in new.values() for r in group.values()),
    )
    if dataset == 'visa':
        for name, pcb in [('non_pcb', False), ('pcb', True)]:
            report[f'seed0_{name}_delta_pp'] = float(np.mean([r['delta_pp'] for r in rows if r['category'].startswith('pcb') == pcb]))
    write_csv(folder / 'leaderboard.csv', ranks)
    write_csv(folder / 'by-category.csv', rows)
    write_csv(folder / 'by-seed.csv', per_seed)
    (folder / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return rows, per_seed, report


def summarize_single_dataset(folder: Path, seeds: list[int], cat: str):
    records = [json.loads((folder / f'seed{s}' / cat / 'metrics.json').read_text()) for s in seeds]
    out = {'folder': folder.name, 'category': cat, 'seeds': seeds,
           'encoder_mib': records[0]['encoder_bytes'] / 1048576.0,
           'bank_kib_mean': float(np.mean([r['bank_bytes'] for r in records])) / 1024.0}
    for m in METRICS:
        vals = np.array([100.0 * r[m] for r in records], dtype=np.float64)
        out[f'{m}_s0'] = float(vals[0])
        out[f'{m}_mean'] = float(vals.mean())
        out[f'{m}_sd'] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def paired_table():
    """Compare v1 and v2 (S14, B14, Dual) against key baselines across VisA & MVTec with Holm correction."""
    comp_models = ('dinomaly-b14-reg4', 'rad-dinov3-b16', 'dinomaly-s14-reg4',
                   'subspacead-b14-reg-ev99', 'subspacead-s14-reg-ev99', 'hybrid-agreement-compact',
                   'supersimplenet-wrn50', 'rd4ad-wrn50-200ep')
    ours_specs = [
        ('multiscale-subspace-s14', {'visa': 'multiscale-subspace-s14', 'mvtec': 'multiscale-subspace-s14-mvtec'}, [0, 1, 2, 3, 4]),
        ('multiscale-subspace-b14', {'visa': 'multiscale-subspace', 'mvtec': 'multiscale-subspace-mvtec'}, [0, 1, 2, 3, 4]),
        ('multiscale-subspace-dual', {'visa': 'multiscale-subspace-dual', 'mvtec': 'multiscale-subspace-mvtec-dual'}, [0]),
        ('multiscale-subspace-v2-s14', {'visa': 'multiscale-subspace-v2-s14', 'mvtec': 'multiscale-subspace-v2-s14-mvtec'}, [0, 1, 2, 3, 4]),
        ('multiscale-subspace-v2-b14', {'visa': 'multiscale-subspace-v2', 'mvtec': 'multiscale-subspace-v2-mvtec'}, [0, 1, 2, 3, 4]),
        ('multiscale-subspace-v2-dual', {'visa': 'multiscale-subspace-v2-dual', 'mvtec': 'multiscale-subspace-v2-mvtec-dual'}, [0, 1, 2, 3, 4]),
    ]
    rows = []
    for ds in ('visa', 'mvtec'):
        ref = {}
        with (REFERENCE_DIR / f'{ds}_per_category.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                ref.setdefault(r['model'], {})[r['category']] = r
        cats = sorted(next(iter(ref.values())))
        for ours_name, folder_map, seeds in ours_specs:
            folder = ROOT / 'outputs' / folder_map[ds]
            if not (folder / f'seed{seeds[0]}' / cats[0] / 'metrics.json').exists():
                continue
            for comp in comp_models:
                if comp not in ref or any(c not in ref[comp] for c in cats):
                    continue
                for metric in ('small_aupro_05', 'aupro_30', 'pixel_ap', 'image_auroc'):
                    if any(ref[comp][c][metric] == '' for c in cats):
                        continue
                    a_s0 = np.array([100 * json.loads((folder / f'seed{seeds[0]}' / c / 'metrics.json').read_text())[metric] for c in cats])
                    a_ms = np.array([
                        100 * np.mean([json.loads((folder / f'seed{s}' / c / 'metrics.json').read_text())[metric] for s in seeds])
                        for c in cats
                    ])
                    b = np.array([100 * float(ref[comp][c][metric]) for c in cats])
                    diff = a_ms - b
                    diff_s0 = a_s0 - b
                    wp = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff, alternative='two-sided').pvalue)
                    tp = 1.0 if np.allclose(diff, 0) else float(stats.ttest_rel(a_ms, b).pvalue)
                    rows.append(dict(
                        dataset=ds, n_classes=len(cats), ours_model=ours_name, competitor=comp, metric=metric,
                        ours_5seed_mean_pct=float(a_ms.mean()), ours_s0_pct=float(a_s0.mean()),
                        competitor_s0_pct=float(b.mean()), diff_ms_pp=float(diff.mean()), diff_s0_pp=float(diff_s0.mean()),
                        wins_ms=int((diff > 0).sum()), wilcoxon_p=wp, paired_t_p=tp, holm_p_by_model_ds=0.0,
                    ))
    # Holm adjust within each (dataset, ours_model, metric) over the 6 competitors
    grp = {}
    for idx, r in enumerate(rows):
        grp.setdefault((r['dataset'], r['ours_model'], r['metric']), []).append(idx)
    for idxs in grp.values():
        adj = holm_adjust([rows[i]['wilcoxon_p'] for i in idxs])
        for i, p_adj in zip(idxs, adj, strict=True):
            rows[i]['holm_p_by_model_ds'] = p_adj
    write_csv(ROOT / 'outputs/multiscale-paired-stats.csv', rows)
    return rows


def plot_localization_chart():
    v2_ready = (ROOT / 'outputs/multiscale-subspace-v2/by-category.csv').exists()
    vb = 'multiscale-subspace-v2' if v2_ready else 'multiscale-subspace'
    vs = 'multiscale-subspace-v2-s14' if v2_ready else 'multiscale-subspace-s14'
    mb = 'multiscale-subspace-v2-mvtec' if v2_ready else 'multiscale-subspace-mvtec'
    ms = 'multiscale-subspace-v2-s14-mvtec' if v2_ready else 'multiscale-subspace-s14-mvtec'
    visa_b14 = {r['category']: r for r in csv.DictReader((ROOT / f'outputs/{vb}/by-category.csv').open())}
    visa_s14 = {r['category']: r for r in csv.DictReader((ROOT / f'outputs/{vs}/by-category.csv').open())}
    mv_b14 = {r['category']: r for r in csv.DictReader((ROOT / f'outputs/{mb}/by-category.csv').open())}
    mv_s14 = {r['category']: r for r in csv.DictReader((ROOT / f'outputs/{ms}/by-category.csv').open())}

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#CCCCCC', 'axes.linewidth': 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=200)
    specs = [
        (axes[0], visa_b14, visa_s14, 'VisA · Đối chứng dẫn đầu: Dinomaly-B/14 (392²)'),
        (axes[1], mv_b14, mv_s14, 'MVTec AD · Đối chứng dẫn đầu: RAD-DINOv3/B16 (448²)'),
    ]
    for ax, d_b14, d_s14, title in specs:
        cats = sorted(d_b14, key=lambda c: float(d_b14[c]['seed0_small_pro']) - float(d_b14[c]['macro_leader_small_pro']))
        y = np.arange(len(cats))
        ref_vals = [float(d_b14[c]['macro_leader_small_pro']) for c in cats]
        s14_vals = [float(d_s14[c]['mean_over_seeds_small_pro']) for c in cats]
        b14_vals = [float(d_b14[c]['mean_over_seeds_small_pro']) for c in cats]
        for yi, r, b in zip(y, ref_vals, b14_vals):
            ax.plot([r, b], [yi, yi], color='#B0BEC5', lw=2.0, zorder=1)
        ax.scatter(ref_vals, y, facecolor='white', edgecolor='#546E7A', s=48, lw=1.4, label='Đối chứng dẫn đầu (392/448 px)', zorder=2)
        ax.scatter(s14_vals, y, color='#1E88E5', marker='^', s=48, label='v2 ViT-S/14 (392+784 px · 5s)', zorder=3)
        ax.scatter(b14_vals, y, color='#00796B', s=54, label='v2 ViT-B/14 (392+784 px · 5s)', zorder=4)
        ax.set_yticks(y, cats)
        ax.set_xlim(38, 101)
        ax.set_xlabel('Small-AUPRO@0.05 (%)')
        ax.set_title(title, fontweight='bold', pad=10)
        ax.grid(axis='x', color='#EEEEEE', lw=0.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle('Định vị lỗi nhỏ trên từng lớp (Mean 5 seeds · Nêu rõ độ phân giải đầu vào)', fontsize=13.5, fontweight='bold', y=0.98)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / 'multiscale-localization.png', dpi=200)
    plt.close(fig)


def plot_pareto_chart():
    prof_path = REFERENCE_DIR / 'resource_profile_summary.csv'
    visa_path = REFERENCE_DIR / 'visa_macro_summary.csv'
    if not prof_path.exists() or not visa_path.exists():
        return
    prof = {r['model']: r for r in csv.DictReader(prof_path.open(encoding='utf-8-sig')) if r['dataset'] == 'visa'}
    visa = {r['model']: r for r in csv.DictReader(visa_path.open(encoding='utf-8-sig'))}
    plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#CCCCCC', 'axes.linewidth': 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200)

    keep = [
        ('multiscale-subspace-v2-s14', 'Ours v2-S/14 (392+784)', '#1E88E5', '^', 100),
        ('multiscale-subspace-v2-b14', 'Ours v2-B/14 (392+784)', '#00796B', 'o', 120),
        ('multiscale-subspace-v2-dual', 'Ours v2-Dual (392+784+768)', '#004D40', 'D', 95),
        ('multiscale-subspace-b14', 'Ours v1-B/14 (392+784)', '#80CBC4', 'o', 60),
        ('subspacead-s14-reg-k48', 'SubspaceAD-S14-k48 (392)', '#FB8C00', 's', 65),
        ('subspacead-s14-reg-ev99', 'SubspaceAD-S14-ev99 (392)', '#F4511E', 's', 65),
        ('hybrid-agreement-compact', 'Hybrid Agreement (224/392)', '#8E24AA', 'P', 80),
        ('dinomaly-s14-reg4', 'Dinomaly-S14 (392)', '#43A047', 'v', 70),
        ('subspacead-b14-reg-ev99', 'SubspaceAD-B14-ev99 (392)', '#E53935', 's', 70),
        ('dinomaly-b14-reg4', 'Dinomaly-B14 (392)', '#2E7D32', 'v', 75),
        ('inp-former-b14-reg4', 'INP-Former-B14 (392)', '#546E7A', 'X', 70),
        ('rd4ad-wrn50', 'RD4AD-WRN50 (256)', '#8D6E63', '>', 65),
        ('supersimplenet-wrn50', 'SuperSimpleNet (256)', '#78909C', '<', 65),
        ('rd4ad-wrn50-200ep', 'RD4AD-200ep (256)', '#5D4037', '>', 65),
        ('rad-dinov3-b16', 'RAD-DINOv3 (448)', '#6D4C41', '*', 110),
    ]
    offsets = {
        'multiscale-subspace-v2-b14': (6, 4),
        'multiscale-subspace-b14': (6, -10),
        'dinomaly-b14-reg4': (6, 4),
        'subspacead-b14-reg-ev99': (6, -9),
        'subspacead-s14-reg-k48': (6, 4),
        'hybrid-agreement-compact': (6, -9),
    }
    for mdl, label, color, marker, sz in keep:
        if mdl not in prof or mdl not in visa:
            continue
        deploy = float(visa[mdl]['deploy_fp16_total_mib'])
        vram = float(prof[mdl]['fwd_vram_peak_mib_mean'])
        sp5 = float(visa[mdl]['small_aupro_05_ms_mean_pct'] or visa[mdl]['small_aupro_05_pct'])
        ia = float(visa[mdl]['image_auroc_ms_mean_pct'] or visa[mdl]['image_auroc_pct'])
        dx, dy = offsets.get(mdl, (5, 3))
        axes[0].scatter(deploy, sp5, color=color, marker=marker, s=sz, label=label, zorder=4)
        axes[0].annotate(label.split(' (')[0], (deploy, sp5), xytext=(dx, dy), textcoords='offset points', fontsize=8)
        axes[1].scatter(vram, sp5, color=color, marker=marker, s=sz, label=f'{label} · I-AUROC {ia:.1f}%', zorder=4)
        axes[1].annotate(label.split(' (')[0], (vram, sp5), xytext=(dx, dy), textcoords='offset points', fontsize=8)

    axes[0].set_xscale('log')
    axes[0].set_xlabel('VisA 12-class FP16 Deploy Size (MiB, log scale)')
    axes[0].set_ylabel('VisA Small-AUPRO@0.05 (%)')
    axes[0].set_title('Độ chính xác vs Dung lượng Triển khai FP16', fontweight='bold')
    axes[0].grid(True, which='both', color='#EEEEEE', lw=0.7)

    axes[1].set_xscale('log')
    axes[1].set_xlabel('Pure-Forward Peak VRAM FP16 (MiB, log scale)')
    axes[1].set_ylabel('VisA Small-AUPRO@0.05 (%)')
    axes[1].set_title('Độ chính xác vs Peak VRAM (Matched FP16)', fontweight='bold')
    axes[1].grid(True, which='both', color='#EEEEEE', lw=0.7)

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('Biên Pareto Hiệu năng — Tài nguyên FP16 trên VisA (Đủ 12 lớp)', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(RESULTS_DIR / 'multiscale-pareto.png', dpi=200)
    plt.close(fig)


def run_all():
    all_reports = {}
    for folder_name, seeds, ds in [
        ('multiscale-subspace', [0, 1, 2, 3, 4], 'visa'),
        ('multiscale-subspace-s14', [0, 1, 2, 3, 4], 'visa'),
        ('multiscale-subspace-dual', [0], 'visa'),
        ('multiscale-subspace-mvtec', [0, 1, 2, 3, 4], 'mvtec'),
        ('multiscale-subspace-s14-mvtec', [0, 1, 2, 3, 4], 'mvtec'),
        ('multiscale-subspace-mvtec-dual', [0], 'mvtec'),
        ('multiscale-subspace-v2', [0, 1, 2, 3, 4], 'visa'),
        ('multiscale-subspace-v2-s14', [0, 1, 2, 3, 4], 'visa'),
        ('multiscale-subspace-v2-dual', [0, 1, 2, 3, 4], 'visa'),
        ('multiscale-subspace-v2-mvtec', [0, 1, 2, 3, 4], 'mvtec'),
        ('multiscale-subspace-v2-s14-mvtec', [0, 1, 2, 3, 4], 'mvtec'),
        ('multiscale-subspace-v2-mvtec-dual', [0, 1, 2, 3, 4], 'mvtec'),
        ('multiscale-subspace-v2-s14-btad', [0, 1, 2, 3, 4], 'btad'),
        ('multiscale-subspace-v2-btad', [0, 1, 2, 3, 4], 'btad'),
        ('multiscale-subspace-v2-btad-dual', [0, 1, 2, 3, 4], 'btad'),
    ]:
        p = ROOT / 'outputs' / folder_name
        if p.exists() and (REFERENCE_DIR / f'{ds}_per_category.csv').exists():
            _, per_seed, rep = summarize(p, seeds, ds)
            all_reports[folder_name] = {'summary': rep, 'per_seed': per_seed}

    for folder_name, seeds, cat in [
        ('multiscale-subspace-s14-kolektor', [0, 1, 2, 3, 4], 'kolektor'),
        ('multiscale-subspace-kolektor', [0, 1, 2, 3, 4], 'kolektor'),
        ('multiscale-subspace-kolektor-dual', [0], 'kolektor'),
        ('multiscale-subspace-s14-magnetic', [0, 1, 2, 3, 4], 'magnetic_tile'),
        ('multiscale-subspace-magnetic', [0, 1, 2, 3, 4], 'magnetic_tile'),
        ('multiscale-subspace-magnetic-dual', [0], 'magnetic_tile'),
        ('multiscale-subspace-v2-s14-kolektor', [0, 1, 2, 3, 4], 'kolektor'),
        ('multiscale-subspace-v2-kolektor', [0, 1, 2, 3, 4], 'kolektor'),
        ('multiscale-subspace-v2-kolektor-dual', [0, 1, 2, 3, 4], 'kolektor'),
        ('multiscale-subspace-v2-s14-magnetic', [0, 1, 2, 3, 4], 'magnetic_tile'),
        ('multiscale-subspace-v2-magnetic', [0, 1, 2, 3, 4], 'magnetic_tile'),
        ('multiscale-subspace-v2-magnetic-dual', [0, 1, 2, 3, 4], 'magnetic_tile'),
    ]:
        p = ROOT / 'outputs' / folder_name
        if p.exists():
            all_reports[folder_name] = summarize_single_dataset(p, seeds, cat)

    paired_table()
    plot_localization_chart()
    plot_pareto_chart()
    (ROOT / 'outputs/multiscale-summary-all.json').write_text(json.dumps(all_reports, indent=2) + '\n', encoding='utf-8')
    print('Updated all multiscale summaries and figures cleanly.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT / 'outputs/multiscale-subspace')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--dataset', choices=('visa', 'mvtec'), default='visa')
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    if args.all:
        run_all()
    else:
        if 0 not in args.seeds or len(set(args.seeds)) != len(args.seeds):
            parser.error('Supply distinct seeds including 0')
        _, _, rep = summarize(args.folder, args.seeds, args.dataset)
        print(json.dumps(rep, indent=2))
