"""Evaluate coreset and centroid combinations for Hybrid Agreement Compact."""

import argparse
from io import BytesIO
import json
import lzma
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_STORED, ZipFile

from predict import Predictor, bank_payload, encoders, predict_compact, start_device

import numpy as np
import torch

from advanced import DENSE, GRIDS, HEADS, IMAGE, compact_wrn_embeddings, moments
from advanced import encode_dino, encode_tensors, views
from benchmark import Localization, measure
from benchmark_compact import ARCHIVE, test_split
from cluster_centroids import fit_centroids
from compression import Bank
from experiment import Scorer, array_save
from fast_inference import ordered_prefetch
from optimize_banks import repack_npz, write_member
from patchcore_budget.datasets import load_manifest, resolve_dataset_path
from patchcore_budget.metrics import binary_auroc
from raw_scores import CosineBank, batches
from summarize import CATEGORIES


# A head override is (retained farthest-first rows, fitted centroids, fitter).
PREFIX = (512, 0, '')
EMA = (0, 512, 'ema')
LLOYD = (0, 512, 'lloyd')
MIX_WRN = (384, 128, 'ema')
MIX_DINO = (512, 256, 'ema')
WIDE = (576, 128, 'ema')
WRN = {'fine': MIX_WRN, 'coarse': MIX_WRN}
DINO = {'mid': MIX_DINO, 'deep': MIX_DINO}
METHODS = {
    'compact': {},
    'coreset-coarse': {'coarse': PREFIX},
    'lloyd-coarse': {'coarse': LLOYD},
    'emeans-coarse': {'coarse': EMA},
    'mix-coarse': {'coarse': MIX_WRN},
    'mix-coarse-wide': {'coarse': WIDE},
    'mix-wrn': WRN,
    'mix-dino': DINO,
    'mix-all': {**WRN, **DINO},
}
DIRECT_METHODS = tuple(METHODS)
COMPONENTS = {
    # map donor, image-score donor
    'mix-fine': ('mix-wrn', 'compact'),
    'mix-coarse-dino': ('mix-dino', 'mix-all'),
    'mix-fine-dino': ('mix-all', 'mix-dino'),
}
METHODS.update({
    'mix-fine': {'fine': MIX_WRN},
    'mix-coarse-dino': {'coarse': MIX_WRN, **DINO},
    'mix-fine-dino': {'fine': MIX_WRN, **DINO},
})


def splits(cache, data, category):
    records = load_manifest(cache / f'{category}.json')['records']
    return {split: [resolve_dataset_path(data, row['path']) for row in records if row['split'] == split]
            for split in ('build', 'calibration')}


def feature_views(inputs, encoder, device):
    low, high = inputs
    wrn, dino = encoder
    fine, coarse = compact_wrn_embeddings(encode_tensors(low, wrn, device, True))
    mid, deep = encode_dino(high, dino, device)
    return dict(zip(HEADS, (fine, coarse, mid, deep), strict=True))


def normal_pool(paths, encoder, device):
    rng = np.random.default_rng(0)
    indices = np.sort(rng.choice(len(paths), min(48, len(paths)), replace=False))
    sample = [paths[i] for i in indices]
    pools = {head: [] for head in HEADS}
    generator = torch.Generator(device=device).manual_seed(0)

    def prepare(batch):
        low, high = zip(*(views(path) for path in batch), strict=True)
        return torch.stack(low), torch.stack(high)

    for inputs in ordered_prefetch(batches(sample, 4), prepare, workers=3):
        cap = (8192 * len(inputs[0]) + len(sample) - 1) // len(sample)
        for head, rows in feature_views(inputs, encoder, device).items():
            order = torch.randperm(len(rows), device=device, generator=generator)[:cap]
            pools[head].append(rows.index_select(0, order))
    return len(sample), {head: torch.cat(rows)[:8192] for head, rows in pools.items()}


def pack_centers(centers, bank):
    peak = 15 if bank.unsigned else 7
    minimum = 0 if bank.unsigned else -7
    quantized = np.rint(centers.cpu().numpy() / bank.scale)
    codes = (np.clip(quantized, minimum, peak) - minimum).astype(np.uint8)
    return codes[:, ::2] | (codes[:, 1::2] << 4)


def replacement_heads(payload, pools, configurations, device):
    overrides = {(head, spec) for variant in configurations for head, spec in METHODS[variant].items()}
    archives, scorers, measurements, fits = {}, {}, [], {}
    with ZipFile(BytesIO(payload)) as original:
        for head, spec in sorted(overrides):
            anchors, size, method = spec
            name = f'{head}.npz.xz'
            if name not in original.namelist():
                raise ValueError(f'The experiment requires a compact {head} bank')
            with np.load(BytesIO(lzma.decompress(original.read(name))), allow_pickle=False) as arrays:
                bank = Bank.from_fields(arrays)
                metadata = {key: arrays[key] for key in ('cal_center', 'cal_scale') if key in arrays}
            if bank.residual.size or bank.projection.size or bank.dimension % 2:
                raise ValueError(f'Unsupported bank transform for {head}')
            if anchors > len(bank.bank):
                raise ValueError(f'{head} bank has too few original prototypes')
            codes = bank.bank[:anchors]
            if size:
                fit_key = (head, size, method)
                if fit_key not in fits:
                    with measure(device) as memory:
                        fitted = fit_centroids(pools[head], size, 0, ema=method == 'ema')
                    fits[fit_key] = pack_centers(fitted, bank)
                    measurements.append(dict(head=head, centers=size, fitter=method,
                                             patches=len(pools[head]), **memory))
                codes = np.concatenate((codes, fits[fit_key]))
            bank.bank = codes
            with np.load(BytesIO(bank.serialize()), allow_pickle=False) as arrays:
                buffer = BytesIO()
                np.savez(buffer, **dict(arrays), **metadata)
            raw = buffer.getvalue()
            archives[head, spec] = repack_npz(raw)
            scorers[head, spec] = (
                Scorer(raw, DENSE if head == 'fine' else IMAGE, device, (GRIDS[head],) * 2)
                if head in ('fine', 'coarse') else CosineBank(raw, device, npz=True))
    return archives, scorers, measurements


def raw_split(paths, encoder, original, replacements, device):
    parts = {(head, None): [] for head in HEADS}
    parts.update({key: [] for key in replacements})
    for low, high in ordered_prefetch(paths, views, workers=3):
        features = feature_views((low.unsqueeze(0), high.unsqueeze(0)), encoder, device)
        for head in HEADS:
            parts[head, None].append(original.raw_head(head, features[head]))
        for (head, spec), scorer in replacements.items():
            rows = features[head]
            score = scorer.raw(rows) if head in ('fine', 'coarse') else scorer.scores(rows)
            parts[head, spec].append(score)
    return {key: torch.cat(values) for key, values in parts.items()}


def choose_raw(rows, overrides):
    return {head: rows[head, overrides.get(head)] for head in HEADS}


def assemble(payload, fitted, overrides, calibration, model, replacement_scorers):
    scorers = dict(model.scorers)
    scorers.update({head: replacement_scorers[head, spec] for head, spec in overrides.items()})
    fresh = moments(choose_raw(calibration, overrides), model.recipe, scorers)
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as original, ZipFile(output, 'w') as compact:
        with np.load(BytesIO(original.read('normal.npz')), allow_pickle=False) as stored:
            stats = dict(stored)
        for name, values in fresh.items():
            if name.split('_', 1)[0] in overrides:
                stats[name] = values
        normal = BytesIO()
        np.savez_compressed(normal, **stats)
        for member in original.infolist():
            head = member.filename.split('.', 1)[0]
            content = original.read(member)
            if head in overrides:
                content = fitted[head, overrides[head]]
            elif member.filename == 'normal.npz':
                content = normal.getvalue()
            write_member(compact, member.filename, content, member.compress_type)
    return output.getvalue()


def bank_path(output, variant, category):
    return output / 'banks' / variant / f'{category}.zip'


def save_json(path, values):
    array_save(path, (json.dumps(values, indent=2) + '\n').encode())


def variant_payload(output, variant, category):
    if variant == 'compact':
        return bank_payload(category, True)[1]
    return bank_path(output, variant, category).read_bytes()


def combine_components(map_payload, image_payload, recipe):
    buffer = BytesIO()
    with (ZipFile(BytesIO(map_payload)) as maps, ZipFile(BytesIO(image_payload)) as images,
          ZipFile(buffer, 'w') as combined):
        recipe_bytes = maps.read('recipe.json')
        if recipe_bytes != images.read('recipe.json'):
            raise ValueError('Cannot combine component scores from different recipes')
        with (np.load(BytesIO(maps.read('normal.npz')), allow_pickle=False) as map_stats,
              np.load(BytesIO(images.read('normal.npz')), allow_pickle=False) as image_stats):
            stats = dict(map_stats)
            for head in recipe.heads:
                name = f'{head}.npz.xz'
                donor = maps if head in recipe.maps else images
                if head in recipe.maps and head in recipe.image and maps.read(name) != images.read(name):
                    raise ValueError(f'Incompatible shared {head} bank')
                write_member(combined, name, donor.read(name), ZIP_STORED)
                if head in recipe.image:
                    stats[f'{head}_image'] = image_stats[f'{head}_image']
        metadata = BytesIO()
        np.savez_compressed(metadata, **stats)
        write_member(combined, 'normal.npz', metadata.getvalue(), ZIP_STORED)
        write_member(combined, 'recipe.json', recipe_bytes, ZIP_STORED)
    return buffer.getvalue()


def compose(args, device, encoder):
    for category in args.categories:
        result = args.output / 'quality' / f'{category}.json'
        saved = json.loads(result.read_text())
        paths, _, fingerprint = test_split(args.cache, args.data, category)
        if saved['fingerprint'] != fingerprint:
            raise ValueError(f'Unexpected prior split for {category}')
        method, baseline = bank_payload(category, True)
        recipe = Predictor(baseline, method, device).recipe
        donors = {name for pair in COMPONENTS.values() for name in pair}
        payloads = {name: variant_payload(args.output, name, category) for name in donors}

        def infer(payload):
            model = Predictor(payload, method, device)
            return predict_compact(paths[0], model, *encoder, device)

        predictions = {name: infer(payload) for name, payload in payloads.items()}
        for variant, (map_donor, image_donor) in COMPONENTS.items():
            payload = combine_components(payloads[map_donor], payloads[image_donor], recipe)
            score, heatmap = infer(payload)
            if not (np.array_equal(heatmap, predictions[map_donor][1])
                    and np.array_equal(score, predictions[image_donor][0])):
                raise ValueError(f'Component predictions changed on {category}/{variant}')
            array_save(bank_path(args.output, variant, category), payload)
            metrics = dict(saved['methods'][map_donor])
            metrics.update(bank_bytes=len(payload), image_auroc=saved['methods'][image_donor]['image_auroc'])
            saved['methods'][variant] = metrics
        saved['composition_smoke_images'] = 1
        save_json(result, saved)
        print(f'{category}: 3 additional compositions verified', flush=True)


def quality(args, device, encoder):
    for category in args.categories:
        result = args.output / 'quality' / f'{category}.json'
        if result.exists():
            saved = json.loads(result.read_text())
            if (set(args.methods) <= set(saved['methods'])
                    and saved['fingerprint'] == test_split(args.cache, args.data, category)[2]):
                print(f'{category}: reused completed quality run', flush=True)
                continue
        paths, ids, manifest = test_split(args.cache, args.data, category)
        normal = splits(args.cache, args.data, category)
        method, payload = bank_payload(category, True)
        baseline = Predictor(payload, method, device)
        sampled, pools = normal_pool(normal['build'], encoder, device)
        fitted, scorers, training = replacement_heads(payload, pools, args.methods, device)
        del pools
        calibration = raw_split(normal['calibration'], encoder, baseline, scorers, device)
        raw = raw_split(paths, encoder, baseline, scorers, device)
        with np.load(args.cache / category / 'test.npz', allow_pickle=False) as stored:
            if ids != stored['image_ids'].tolist():
                raise ValueError(f'Cached image IDs differ for {category}')
            labels, masks = stored['labels'], stored['masks']
        evaluator = Localization(masks).on_device(device)
        results, map_metrics = {}, {}
        for variant in args.methods:
            overrides = METHODS[variant]
            content = assemble(payload, fitted, overrides, calibration, baseline, scorers) if overrides else payload
            if overrides:
                array_save(bank_path(args.output, variant, category), content)
            model = Predictor(content, method, device) if overrides else baseline
            scores = choose_raw(raw, overrides)
            image_auroc = binary_auroc(labels, model.image_scores(scores).cpu().numpy())
            signature = tuple((head, overrides.get(head)) for head in model.recipe.maps)
            if signature not in map_metrics:
                maps = model.heatmaps(scores, masks.shape[1:])
                map_metrics[signature] = evaluator.evaluate_device(maps)
                del maps
            results[variant] = dict(bank_bytes=len(content), image_auroc=image_auroc, **map_metrics[signature])
            del model
        save_json(result, dict(category=category, fingerprint=manifest, test_images=len(paths),
                               calibration_images=len(normal['calibration']), build_sample=sampled,
                               methods=results, fitting=training))
        print(f'{category}: {len(paths)} images, {len(results)} configurations', flush=True)
        del baseline, scorers, calibration, raw, evaluator
        torch.cuda.empty_cache()


def profile(args, device, encoder):
    results = []
    for category in args.categories:
        paths, _, _ = test_split(args.cache, args.data, category)
        paths = [paths[index] for index in np.linspace(0, len(paths) - 1, 10, dtype=int)]
        method, baseline = bank_payload(category, True)
        for variant in args.methods:
            payload = baseline if variant == 'compact' else variant_payload(args.output, variant, category)
            before = torch.cuda.memory_allocated(device)
            model = Predictor(payload, method, device)
            bank_vram = torch.cuda.memory_allocated(device) - before
            for path in paths[:3]:
                predict_compact(path, model, *encoder, device)
            timings = []
            with measure(device) as memory:
                for path in paths:
                    start = perf_counter()
                    predict_compact(path, model, *encoder, device)
                    torch.cuda.synchronize(device)
                    timings.append((perf_counter() - start) * 1000)
            results.append(dict(category=category, method=variant, bank_bytes=len(payload), images=len(paths),
                                bank_vram_bytes=bank_vram, p50_ms=np.median(timings),
                                p95_ms=np.percentile(timings, 95), **memory))
            print(f'{category}/{variant}: {memory["vram_peak_bytes"] / 2**20:.2f} MiB VRAM', flush=True)
            del model
            torch.cuda.empty_cache()
    return dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__, rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    parser.add_argument('--phase', choices=('quality', 'compose', 'profile'), default='quality')
    parser.add_argument('--profile-name', default='profile.json')
    args = parser.parse_args()
    if args.methods is None:
        args.methods = DIRECT_METHODS if args.phase == 'quality' else tuple(METHODS)
    with torch.inference_mode():
        device = start_device()
        encoder = encoders('hybrid-agreement', device, ARCHIVE, low_memory=True)
        if args.phase == 'quality':
            quality(args, device, encoder)
        elif args.phase == 'compose':
            compose(args, device, encoder)
        else:
            save_json(args.output / args.profile_name, profile(args, device, encoder))


if __name__ == '__main__':
    main()
