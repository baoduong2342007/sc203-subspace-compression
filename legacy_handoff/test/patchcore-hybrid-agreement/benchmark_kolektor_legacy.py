"""Run the earlier PatchCore benchmark harnesses on the locked Kolektor split."""

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import mkdtemp
from types import SimpleNamespace

from benchmark_kolektor import CATEGORY

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'patchcore-compression'
for path in (SOURCE / 'PatchCore-Comparison', SOURCE / 'PatchCore-Advanced', SOURCE / 'PatchCore-All', SOURCE):
    sys.path.insert(0, str(path))
sys.path.insert(0, str(SOURCE / 'PatchCore-All' / '.hf-compat'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


@contextmanager
def full_frame_cache():
    from torchvision.transforms import functional as transforms

    resize = transforms.resize

    def square(image, size, *args, **kwargs):
        return resize(image, (size, size) if isinstance(size, int) else size, *args, **kwargs)

    transforms.resize = square
    try:
        yield
    finally:
        transforms.resize = resize


def cache_features(data, work):
    from patchcore_budget.features import extract_mvtec
    from patchcore_budget.io import sha256
    import torch

    torch.set_num_threads(2)
    folder = work / 'cache'
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / f'{CATEGORY}.json'
    source = data / 'manifest.json'
    if manifest.exists() and sha256(manifest) != sha256(source):
        raise ValueError('The legacy cache has a different split')
    if not manifest.exists():
        copyfile(source, manifest)
    target = folder / CATEGORY
    if (target / 'extraction.json').exists():
        return
    staging = Path(mkdtemp(prefix=f'.{CATEGORY}-', dir=folder))
    with full_frame_cache():
        extract_mvtec(manifest, data, staging, image_size=224, resize_size=224,
                      device='cuda:0', batch_size=8)
    staging.replace(target)
    print(f'WideResNet feature cache ready at {target}', flush=True)


def image_tensor(path, size=224, *, copy_rgb=True):
    from PIL import Image
    from torchvision.transforms import functional as transforms

    with Image.open(path) as image:
        rgb = image.convert('RGB') if copy_rgb or image.mode != 'RGB' else image
        image = rgb.resize((size, size), Image.Resampling.BILINEAR)
    return transforms.normalize(transforms.to_tensor(image), [.485, .456, .406], [.229, .224, .225])


def full_frame_views(path, need_wrn=True, need_dino=True):
    return (image_tensor(path, 224) if need_wrn else None,
            image_tensor(path, 392) if need_dino else None)


def set_preprocessing():
    import profile_resources

    profile_resources.prepare_image = image_tensor
    import raw_scores

    raw_scores.views = full_frame_views


def run_reference(args, work):
    from filelock import FileLock

    set_preprocessing()
    if args.method in ('amazon-fp32-1pct', 'amazon-fp32-10pct'):
        import upstream_baseline as reference

        options = dict(fraction=.01 if args.method.endswith('-1pct') else .10, seed=0)
        targets = {'fit': f'build/{args.method}-{CATEGORY}.json',
                   'quality': f'quality/{CATEGORY}/0-{args.method}.json',
                   'profile': f'resources/{args.method}-{CATEGORY}.json'}
    else:
        import reference_runs as reference

        reference.CATEGORIES = (CATEGORY,)
        options = dict(method=args.method, checkpoint_root=None,
                       device='cpu' if args.method == reference.MH else 'cuda:0')
        scope = 'unified' if args.method == reference.LITE else CATEGORY
        targets = {'fit': f'build/{args.method}-{scope}.json',
                   'quality': f'references/quality/{args.method}/{CATEGORY}.json',
                   'profile': f'references/profile/{args.method}/{CATEGORY}.json'}
    reference.WORK = work
    output = work / 'references-run'
    output.mkdir(exist_ok=True)
    with FileLock(str(output / f'{args.method}.lock')):
        for phase in args.reference_phases:
            if (output / targets[phase]).is_file():
                continue
            reference.run(SimpleNamespace(phase=phase, categories=[CATEGORY], data=args.data.resolve(),
                                          output=output, **options))


def run_variants(args, work):
    import benchmark
    from experiment import start_device

    device = start_device()
    cache = work / 'cache' / CATEGORY
    if args.phase == 'compression':
        benchmark.run_category(cache, work / 'confirm', args.seeds, device, benchmark.METHODS,
                               True, stream_test=True)
        benchmark.export(work / 'confirm')
        return
    if args.phase == 'patch-scores':
        import score_tuning

        source = SOURCE / 'PatchCore-All/results/all-configurations.csv'
        with source.open(newline='', encoding='utf-8-sig') as stream:
            expected = {row['id']: row['seeds'].split()
                        for row in csv.DictReader(stream) if row['group'] == 'Điểm patch'}
        for seed in args.seeds:
            methods = [name for name in score_tuning.SETTINGS if name != 'baseline'
                       and (str(seed) in expected.get(name, ()) or name in ('local-contrast', 'layer2-contrast'))]
            score_tuning.run_category(cache, work / 'confirm', work / 'score-confirm', [seed],
                                      methods, device, stream_test=True)
        benchmark.export(work / 'score-confirm')
        return
    if args.phase == 'int4-ablation':
        import run_ablation

        output = work / 'ablation-confirm'
        output.mkdir(exist_ok=True)
        run_ablation.run_category(work, CATEGORY, output, device, stream_test=True)
        return
    if args.phase == 'lossless':
        import lossless_experiment

        lossless_experiment.CATEGORIES = (CATEGORY,)
        prior, output = work / 'score-confirm', work / 'lossless-confirm'
        lossless_experiment.compress(prior, output)
        lossless_experiment.verify(work / 'cache', prior, output, device)
        return
    if args.phase in ('balanced', 'robust'):
        run_map_grid(args, work)
        return
    if args.phase == 'tiled':
        import legacy_tiled

        legacy_tiled.WORK, legacy_tiled.CATEGORIES = work, (CATEGORY,)
        legacy_tiled.run()
        return
    if args.phase == 'fast':
        set_preprocessing()
        import inference_experiment

        inference_experiment.prepare_image = image_tensor
        inference_experiment.CATEGORIES = inference_experiment.PROFILE_CLASSES = (CATEGORY,)
        output = work / 'fast-confirm'
        output.mkdir(exist_ok=True)
        inference_experiment.scoring_trials(work, args.data, output)
        inference_experiment.check_accuracy(work, output)
        inference_experiment.pipeline_trials(work, args.data, output)
        return
    if args.phase in ('allocation-v1', 'allocation-v2', 'baseline-pca'):
        run_pilot(args, work, device)
        return
    set_preprocessing()
    if args.phase in ('hybrid-historical', 'hybrid-ablation'):
        run_hybrid(args, work)
    else:
        run_comparison(args, work, device)


def run_hybrid(args, work):
    import advanced
    import raw_scores

    output = work / 'hybrid-historical'
    raw_scores.WORK = advanced.WORK = work
    raw_scores.OLD = work / 'comparison'
    options = dict(output=output, data=args.data, categories=[CATEGORY], seeds=args.seeds,
                   methods=advanced.METHODS)
    if args.phase == 'hybrid-historical':
        raw_scores.materialize(SimpleNamespace(**options))
        advanced.quality(SimpleNamespace(**options))
        import select_on_normal

        select_on_normal.CATEGORIES = (CATEGORY,)
        select_on_normal.run(SimpleNamespace(**options))
        return

    import ablation
    import ablation_banks

    ablation.CATEGORIES = ablation_banks.CATEGORIES = (CATEGORY,)
    ablation.RESULTS = ablation_banks.RESULTS = output
    ablation.WORK = work
    ablation_banks.run(args.data, output / 'ablation')
    ablation.quality(SimpleNamespace(data=args.data, output=output / 'ablation'))


def run_map_grid(args, work):
    if args.phase == 'balanced':
        import search_balanced_maps as maps

        folder = 'PatchCore-INT4-Balanced/results'
        action, grid = maps.collect, maps.GRID
        keys = ('window', 'strength', 'sigma')
        convert = lambda row: (int(row[keys[0]]), float(row[keys[1]]), int(row[keys[2]]))
    else:
        import search_robust_maps as maps

        folder = 'PatchCore-INT4-Robust/results'
        action, grid = maps.run, maps.OPTIONS

        def convert(row):
            mode, width, quantile = row['config'].split(':')
            return mode, int(width), float(quantile)

    maps.CATEGORIES = (CATEGORY,)
    output = work / folder
    output.mkdir(parents=True, exist_ok=True)
    with (SOURCE / folder / 'confirm.csv').open(newline='', encoding='utf-8-sig') as stream:
        confirmed = tuple(dict.fromkeys(convert(row) for row in csv.DictReader(stream)))
    action(work, output, 'screen', grid, [0])
    action(work, output, 'confirm', confirmed, args.seeds)


def run_pilot(args, work, device):
    set_preprocessing()
    import pilots
    import reference_runs

    pilots.WORK = reference_runs.WORK = work
    pilots.OUT = work
    extract = pilots.extract_mvtec

    def extract_square(*values, **options):
        return extract(*values, image_size=224, resize_size=224, **options)

    pilots.extract_mvtec = extract_square
    with full_frame_cache():
        if args.phase == 'baseline-pca':
            pilots.fixed_pca(args.data, [CATEGORY], device)
        else:
            group = args.phase.replace('allocation-', 'Allocation ')
            pilots.allocation(CATEGORY, args.data, device, group, args.seeds)


def run_comparison(args, work, device):
    import deployment
    import dual_head
    import early_features
    import experiment

    for module in (experiment, early_features, dual_head, deployment):
        module.WORK = work
    output = work / 'comparison'
    options = dict(output=output, data=args.data, categories=[CATEGORY], seeds=args.seeds,
                   stream_test=True)
    if args.phase == 'comparison':
        with (SOURCE / 'PatchCore-All/results/all-configurations.csv').open(
                newline='', encoding='utf-8-sig') as stream:
            rows = [row for row in csv.DictReader(stream) if row['group'] == 'Benchmark rộng']
        for seed in args.seeds:
            old_methods = {row['id'] for row in rows if str(seed) in row['seeds'].split()}
            variants = [name for name in experiment.VARIANTS if name not in experiment.EARLY
                        and name in old_methods]
            if variants:
                experiment.evaluate(SimpleNamespace(**(options | dict(variants=variants, seeds=[seed]))))
    elif args.phase == 'early':
        early_features.run(SimpleNamespace(**options, variants=experiment.EARLY))
    elif args.phase == 'dual':
        encoder = deployment.create_encoder(device, dual_head.DENSE, True)
        dual_head.quality(SimpleNamespace(**options), device, encoder)
    else:
        with (SOURCE / 'PatchCore-All/results/all-configurations.csv').open(
                newline='', encoding='utf-8-sig') as stream:
            runtime = [(row['id'].rsplit(' · ', 1), row['seeds'].split())
                       for row in csv.DictReader(stream) if row['group'] == 'Backend']
        for (variant, backend), seeds in runtime:
            selected = [seed for seed in args.seeds if str(seed) in seeds]
            if backend == 'fp16-packed' and selected:
                deployment.evaluate(SimpleNamespace(**(options | dict(variant=variant, also=[], seeds=selected))))
            deployment.profile(SimpleNamespace(**options, variant=variant, backend=backend))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('cache', 'reference', 'compression', 'patch-scores',
                                         'int4-ablation', 'lossless', 'balanced', 'robust', 'tiled', 'fast',
                                         'allocation-v1', 'allocation-v2', 'baseline-pca', 'comparison',
                                         'early', 'dual', 'backends', 'hybrid-historical', 'hybrid-ablation'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--method')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--reference-phases', nargs='+', choices=('fit', 'quality', 'profile'),
                        default=('fit', 'quality', 'profile'))
    args = parser.parse_args()
    work = args.work.resolve()
    if args.phase == 'cache':
        cache_features(args.data.resolve(), work)
    elif args.phase == 'reference':
        if args.method is None:
            parser.error('--method is required for reference')
        import torch

        with torch.inference_mode():
            run_reference(args, work)
    else:
        import torch

        with torch.inference_mode():
            run_variants(args, work)


if __name__ == '__main__':
    main()
