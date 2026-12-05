"""Compare the original and compact Hybrid Agreement on the locked MVTec split."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from predict import CHECKPOINTS, ROOT, Predictor, bank_payload, encoders, predict_compact, predict_path, start_device

import numpy as np
import torch

from advanced import compact_wrn_embeddings, embeddings, encode_dino, encode_tensors, views
from benchmark import Localization, measure
from patchcore_budget.datasets import load_manifest, resolve_dataset_path
from patchcore_budget.io import sha256
from patchcore_budget.metrics import binary_auroc
from summarize import CATEGORIES

ARCHIVE = CHECKPOINTS / 'encoders'


def test_split(cache, data, category):
    manifest = cache / f'{category}.json'
    rows = [row for row in load_manifest(manifest)['records'] if row['split'] == 'test']
    paths = [resolve_dataset_path(data, row['path']) for row in rows]
    return paths, [row['image_id'] for row in rows], sha256(manifest)


def make_model(category, device, compact):
    method, payload = bank_payload(category, compact)
    return Predictor(payload, method, device), len(payload)


def compare(path, before, after, original, compact, device, *, end_to_end):
    if end_to_end:
        expected = predict_path(path, before, *original, device)
        observed = predict_compact(path, after, *compact, device)
    else:
        # Share encoder forwards. Both scoring paths still run on each image.
        wrn, dino = original
        low, high = views(path)
        layers = encode_tensors(low.unsqueeze(0), wrn, device, True)
        tokens = encode_dino(high.unsqueeze(0), dino, device)
        expected = before.predict(before.raw(embeddings(layers), tokens))
        observed = after.predict(after.raw(compact_wrn_embeddings(layers), tokens))
        expected = tuple(values.cpu().numpy() for values in expected)
        observed = tuple(values.cpu().numpy() for values in observed)
    if not all(np.array_equal(left, right) for left, right in zip(expected, observed, strict=True)):
        raise ValueError(f'Different outputs for {path}')
    return expected


def verify(args):
    device = start_device()
    original = encoders('hybrid-agreement', device, ARCHIVE)
    compact = encoders('hybrid-agreement', device, ARCHIVE, low_memory=True)
    for left, right in zip(original, compact, strict=True):
        left, right = left.state_dict(), right.state_dict()
        if left.keys() != right.keys() or any(not torch.equal(left[key], right[key]) for key in left):
            raise ValueError('Compact loading changed encoder weights')
    result = []
    for category in args.categories:
        paths, ids, fingerprint = test_split(args.cache, args.data, category)
        before, original_bytes = make_model(category, device, False)
        after, compact_bytes = make_model(category, device, True)
        scores, maps = [], []
        for index, path in enumerate(paths):
            score, heatmap = compare(path, before, after, original, compact, device, end_to_end=index == 0)
            scores.append(score)
            maps.append(heatmap)
        with np.load(args.cache / category / 'test.npz', allow_pickle=False) as stored:
            if ids != stored['image_ids'].tolist():
                raise ValueError(f'Cached test order differs for {category}')
            labels, masks = stored['labels'], stored['masks']
        evaluator = Localization(masks).on_device(device)
        metrics = evaluator.evaluate_device(np.concatenate(maps))
        result.append(dict(category=category, images=len(paths), full_pipeline_pairs=1, manifest_sha256=fingerprint,
                           original_bytes=original_bytes, compact_bytes=compact_bytes,
                           image_auroc=binary_auroc(labels, np.concatenate(scores)), **metrics))
        print(f'{category}: {len(paths)} scores and maps identical', flush=True)
        del before, after, evaluator
    return result


def profile(args, compact):
    device = start_device()
    infer = predict_compact if compact else predict_path
    category = args.categories[0]
    paths, _, _ = test_split(args.cache, args.data, category)
    with measure(device) as startup:
        model, _ = make_model(category, device, compact)
        encoder = encoders('hybrid-agreement', device, ARCHIVE, low_memory=compact)
        infer(paths[0], model, *encoder, device)
    del model
    rows = []
    for category in args.categories:
        paths, _, _ = test_split(args.cache, args.data, category)
        paths = [paths[index] for index in np.linspace(0, len(paths) - 1, 20, dtype=int)]
        model, bank_bytes = make_model(category, device, compact)
        for path in paths[:5]:
            infer(path, model, *encoder, device)
        timing = []
        with measure(device) as memory:
            for path in paths:
                start = perf_counter()
                infer(path, model, *encoder, device)
                torch.cuda.synchronize(device)
                timing.append((perf_counter() - start) * 1000)
        rows.append(dict(category=category, images=len(paths), bank_bytes=bank_bytes,
                         p50_ms=np.median(timing), p95_ms=np.percentile(timing, 95), **memory))
        print(f'{category}: {np.median(timing):.1f} ms, {memory["vram_peak_bytes"] / 2**20:.2f} MiB VRAM',
              flush=True)
        del model
    return dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(device), startup=startup, classes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument('--phase', choices=('all', 'original', 'compact', 'quality'), default='all')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'all':
        for phase in ('original', 'compact', 'quality'):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--phase', phase], check=True)
        return
    with torch.inference_mode():
        result = verify(args) if args.phase == 'quality' else profile(args, args.phase == 'compact')
    path = args.output / f'{args.phase}.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


if __name__ == '__main__':
    main()
