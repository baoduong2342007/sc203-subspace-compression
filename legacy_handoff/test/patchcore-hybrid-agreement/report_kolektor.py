"""Check and export measured KolektorSDD2 results and historical coverage."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from statistics import mean

METRICS = ('image_auroc', 'small_aupro_05', 'aupro_05', 'aupro_30')
HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'reports' / 'results' / 'all-configurations.csv'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_rows(path):
    if path.is_file():
        with path.open(newline='', encoding='utf-8-sig') as stream:
            yield from csv.DictReader(stream)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    pending = path.with_suffix('.tmp')
    with pending.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def transfer(root, digest):
    q_path, p_path = (root / 'transfer' / f'{name}.json' for name in ('quality', 'profile'))
    q, p = read(q_path), read(p_path)
    if q['manifest_sha256'] != digest or p['manifest_sha256'] != digest:
        raise ValueError('Transfer quality/profile manifests differ')
    if (q['build_images'], q['calibration_images'], q['test_images'], q['defective'],
            q['localization_images']) != (256, 64, 1004, 110, 1004):
        raise ValueError('Unexpected transfer split counts')
    quality, profiles = ({row['model']: row for row in document['results']} for document in (q, p))
    if len(quality) != 79 or quality.keys() != profiles.keys() or p['checked_execution_pairs'] != 10:
        raise ValueError('The transfer benchmark must include the same 79 quality and profile rows')
    rows = []
    for name, result in quality.items():
        profile = profiles[name]
        if result['bank_bytes'] != profile['bank_bytes'] or profile['images'] != 10:
            raise ValueError(f'Transfer artifact/profile mismatch for {name}')
        rows.append(dict(configuration=name, seed=0, test_images=q['test_images'],
                         **{f'{key}_pct': 100 * result[key] for key in METRICS},
                         bank_KiB=result['bank_bytes'] / 1024,
                         peak_RSS_MiB=profile['rss_peak_bytes'] / 2**20,
                         peak_CUDA_allocated_MiB=profile['vram_peak_bytes'] / 2**20,
                         peak_CUDA_reserved_MiB=profile['vram_reserved_peak_bytes'] / 2**20,
                         bank_VRAM_MiB=profile['bank_vram_bytes'] / 2**20,
                         latency_p50_ms=profile['p50_ms'], latency_p95_ms=profile['p95_ms'],
                         manifest_sha256=digest))
    return rows


def historical(root, digest):
    rows = {}

    def add(group, name, row, source, *, bank_bytes=None, image_auroc=None):
        if (row.get('manifest_sha256') or row.get('manifest')) != digest:
            raise ValueError(f'Historical manifest mismatch in {source}')
        n = int(row.get('test_images') or row.get('images') or 1004)
        if n != 1004:
            raise ValueError(f'Unexpected historical test size in {source}')
        metrics = {f'{k}_pct': 100 * float(image_auroc if k == 'image_auroc'
                   and image_auroc is not None else row[k]) for k in METRICS}
        if any(not isfinite(value) or not 0 <= value <= 100.00001 for value in metrics.values()):
            raise ValueError(f'Invalid history metrics in {source}')
        size = bank_bytes or row.get('artifact_bytes') or row.get('bank_bytes') or row.get('bytes')
        key = group, name, int(row.get('seed', 0))
        rows[key] = dict(group=group, configuration=name, seed=key[2], test_images=n, **metrics,
                         bank_KiB=float(size) / 1024 if size else None,
                         source=str(source.relative_to(root)), manifest_sha256=digest)

    def collect(group, pattern):
        for path in sorted(root.glob(pattern)):
            payload = read(path)
            for row in payload if isinstance(payload, list) else [payload]:
                add(group, row['method'], row, path)

    collect('Đối chứng', 'references-run/quality/kolektor/*.json')
    collect('Đối chứng', 'references-run/references/quality/*/kolektor.json')
    collect('Điểm patch', 'score-confirm/kolektor/*/metrics.json')
    collect('Ablation INT4 ban đầu', 'ablation-confirm/kolektor.json')
    collect('Benchmark rộng', 'comparison/quality/kolektor/*.json')
    collect('Hybrid DINOv2', 'hybrid-historical/quality/kolektor/*.json')
    collect('Ablation Hybrid Mid', 'hybrid-historical/ablation/quality/kolektor/*.json')
    for group in ('Allocation v1', 'Allocation v2', 'Baseline PCA'):
        collect(group, f'pilots/{group}/*/*/kolektor.json')
    for budget in (256, 512):
        selected = rows.get(('Allocation v2', f'variance · {budget} KiB', 0))
        if selected:
            tag = f'Ứng viên PCA theo ngưỡng phương sai 95% · {budget} KiB'
            rows['Allocation v2', tag, 0] = dict(selected, configuration=tag)

    for source in sorted(root.glob('confirm/kolektor/*/metrics.json')):
        for row in read(source):
            label = f" · trần {row['budget'] // 1024} KiB" if row['budget'] else ''
            add('Nén bank', row['method'] + label, row, source)

    verify = root / 'lossless-confirm/verification.csv'
    verified = {row['seed']: row for row in csv_rows(verify)}
    compression = root / 'lossless-confirm/compression.csv'
    sizes = {}
    if compression.is_file():
        codec = read(compression.with_suffix('.json'))['codec']
        for row in csv_rows(compression):
            seed = row['seed']
            if row['codec'] == codec:
                sizes[seed] = row['bytes']
            if seed in verified:
                add('Codec lossless', row['codec'], verified[seed], verify, bank_bytes=row['bytes'])
    for row in verified.values():
        add('INT4 Fast', 'Layer2 + contrast 7×7', row, verify)
    for source in sorted(root.glob('PatchCore-All/results/legacy-tiled/kolektor/*.json')):
        add('INT4 Fast', 'Scorer · tiled', read(source), source)
    fast = root / 'fast-confirm/scoring.json'
    if fast.is_file() and (root / 'fast-confirm/accuracy.csv').is_file():
        for entry in read(fast)['results']:
            if entry['exact'] and entry['mode'] != 'tiled':
                for row in verified.values():
                    add('INT4 Fast', f"Scorer · {entry['mode']}", row, verify)
        for stage in {row['stage'] for row in csv_rows(root / 'fast-confirm/pipeline.csv')}:
            for row in verified.values():
                add('INT4 Fast', f'Layer2 7×7 · {stage}', row, verify)

    for source in sorted(root.glob('PatchCore-INT4-Balanced/results/*-kolektor.json')):
        for row in read(source):
            name = f"w={row['window']} strength={float(row['strength']):g} σ={row['sigma']}"
            add('INT4 Balanced', name, row, source, bank_bytes=sizes.get(str(row['seed'])))
    for source in sorted(root.glob('PatchCore-INT4-Robust/results/*-kolektor.json')):
        for row in read(source):
            name = ':'.join(map(str, row['config']))
            for top in (1, 4, 16, 32):
                add('INT4 Robust', f'{name} · top-{top}', row, source,
                    bank_bytes=sizes.get(str(row['seed'])), image_auroc=row[f'image_auc_{top}'])

    selection = root / 'hybrid-historical/normal-selection.json'
    if selection.is_file():
        chosen = read(selection)['kolektor']
        for path in sorted(root.glob(f'hybrid-historical/quality/kolektor/*-{chosen}.json')):
            add('Hybrid DINOv2', 'normal-adaptive', read(path), path)
    for source in sorted(root.glob('comparison/runtime_quality/kolektor/*.json')):
        row = read(source)
        add('Backend', f"{row['method']} · {row['backend']}", row, source)
    for source in sorted(root.glob('comparison/runtime/*.json')):
        row = read(source)
        variant, backend = row['method'], row['backend']
        for (group, name, seed), result in list(rows.items()):
            eligible = (group, name) == (('Backend', f'{variant} · fp16-packed')
                                         if backend.startswith('fp16') else ('Benchmark rộng', variant))
            if eligible and (group, name) != ('Backend', f'{variant} · {backend}'):
                rows['Backend', f'{variant} · {backend}', seed] = dict(
                    result, group='Backend', configuration=f'{variant} · {backend}')
    return rows


def coverage(rows):
    table, aggregate = [], []
    for row in csv_rows(ORIGINAL):
        group, name = row['group'], row['id']
        seeds = [int(seed) for seed in row['seeds'].split()]
        if name == 'mh-streaming-original':
            seeds = [0]
        present = [rows[group, name, seed] for seed in seeds if (group, name, seed) in rows]
        table.append(dict(group=group, configuration=name, expected_seeds=' '.join(map(str, seeds)),
                          measured_seeds=' '.join(str(r['seed']) for r in present),
                          completed=len(seeds) == len(present)))
        if present:
            fields = (*[f'{key}_pct' for key in METRICS], 'bank_KiB')
            available = {key: [r[key] for r in present if r[key] is not None] for key in fields}
            aggregate.append(dict(**table[-1], **{k: mean(v) if v else None for k, v in available.items()}))
    return table, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args()
    with args.manifest.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    latest = transfer(args.runs, digest)
    rows = historical(args.runs / 'legacy', digest)
    evidence, aggregate = coverage(rows)
    write_csv(args.runs / 'transfer.csv', latest)
    write_csv(args.runs / 'historical-per-seed.csv', list(rows.values()))
    write_csv(args.runs / 'historical-summary.csv', aggregate)
    write_csv(args.runs / 'historical-coverage.csv', evidence)
    print(f'Transfer: {len(latest)} profiles and quality rows. '
          f'Historical: {sum(row["completed"] for row in evidence)}/{len(evidence)} complete '
          f'configurations, {len(rows)} per-seed quality rows.', flush=True)


if __name__ == '__main__':
    main()
