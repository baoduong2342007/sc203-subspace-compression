"""Fit and evaluate small-defect localization variants on locked VisA splits."""
import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
import sys
from time import perf_counter
from zipfile import ZipFile

from predict import ROOT, encoders, start_device
import numpy as np
import torch

from advanced import HEADS, RECIPES, compact_wrn_embeddings, encode_tensors, moments
from benchmark import coreset
from benchmark_magnetic import (DENSE, IMAGE, METHOD, CosineBank, FoundationHeads, Scorer,
                                add_spatial, sample_pools, scores_on, serialize_hybrid)
from compression import fit_bank
from experiment import array_save
from fast_inference import ordered_prefetch
from optimize_banks import repack_npz, write_member
from raw_scores import full_frame_sizes, full_frame_views
from search_50 import TrialPredictor, package, predict_trial

project_paths = sys.path.copy()
sys.path.append(str(ROOT.parent / 'sota-competitors-benchmark'))
from common import evaluate_predictions, load_visa_split, save_json
sys.path[:] = project_paths

OUTPUT = ROOT / 'outputs/visa-detail448'


def baseline(split, encoder, device):
    pools = sample_pools(split['build']['paths'], encoder, device)
    banks, scorers = {}, {}
    for head in HEADS:
        wrn = head in ('fine', 'coarse')
        selected = coreset(pools[head], 740 if wrn else 1024, 0)
        bank = fit_bank(pools[head], selected, 4, unsigned=wrn).serialize()
        banks[head] = bank
        if wrn:
            side = 56 if head == 'fine' else 28
            scorer = Scorer(bank, DENSE if head == 'fine' else IMAGE, device, (side, side))
        else:
            scorer = CosineBank(bank, device, npz=True)
        scorers[head, None] = scorer
    del pools
    cal, _ = scores_on(split['calibration']['paths'], encoder, scorers, FoundationHeads({}, device, ()), device)
    normal = {head: cal[head, None] for head in HEADS}
    banks['coarse'] = add_spatial(banks['coarse'], normal['coarse'])
    scorers['coarse', None] = Scorer(banks['coarse'], IMAGE, device, (28, 28))
    payload = serialize_hybrid(METHOD, banks, normal, {h: scorers[h, None] for h in HEADS}, compact=True)
    return package(payload, {}, {}, 'fine-context')


def detail_features(paths, wrn, device):
    for (view,) in ordered_prefetch(paths, lambda p: full_frame_sizes(p, (448,)), workers=3):
        layers = encode_tensors(view.unsqueeze(0), wrn, device, True)
        yield compact_wrn_embeddings(layers)[0]


def fit_detail(payload, split, wrn, device):
    rng = np.random.default_rng(0)
    paths = split['build']['paths']
    sample = sorted(rng.choice(len(paths), min(128, len(paths)), replace=False))
    parts = []
    for features in detail_features([paths[i] for i in sample], wrn, device):
        indices = rng.choice(len(features), 256, replace=False)
        parts.append(features.index_select(0, torch.as_tensor(indices, device=device)))
    pool = torch.cat(parts)
    selected = coreset(pool, min(640, len(pool)), 0)
    bank = fit_bank(pool, selected, 4, unsigned=True).serialize()
    scorer = Scorer(bank, DENSE, device, (112, 112))
    normal = torch.cat([scorer.raw(f) for f in detail_features(split['calibration']['paths'], wrn, device)])
    recipe = replace(RECIPES[METHOD], maps={'fine': 1.}, image={})
    fresh = moments({'fine': normal}, recipe, {'fine': scorer}, fine_grid=112)
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as src, ZipFile(output, 'w') as dst:
        with np.load(BytesIO(src.read('normal.npz')), allow_pickle=False) as fields:
            stats = {**dict(fields), **fresh}
        stream = BytesIO()
        np.savez_compressed(stream, **stats)
        trial = json.loads(src.read('trial.json'))
        if trial['policy'] != 'fine-context':
            raise ValueError('Expected a fine-context bank')
        changes = {'fine.npz.xz': repack_npz(bank), 'normal.npz': stream.getvalue(),
                   'trial.json': json.dumps(dict(trial, detail448=True)).encode()}
        for item in src.infolist():
            value = changes[item.filename] if item.filename in changes else src.read(item)
            write_member(dst, item.filename, value, item.compress_type)
    if output.tell() > 600 * 1024:
        raise ValueError(f'Detail bank exceeds 600 KiB: {output.tell()} bytes')
    return output.getvalue()


def evaluate(category, data, encoder, device, base_path, detail_path):
    paths = data['splits']['test']['paths']
    report = dict(category=category, seed=0, manifest_sha256=data['manifest_sha256'],
                  test_images=len(paths), gpu=torch.cuda.get_device_name(device), torch=torch.__version__)
    records = [('baseline', base_path), (detail_path.stem, detail_path)]
    if category == 'pcb3':
        records.reverse()
    reference_scores = None
    for label, bank_path in records:
        payload = bank_path.read_bytes()
        if label == 'registered':
            from registered_context import RegisteredPredictor
            model = RegisteredPredictor(payload, device)
            infer = partial(model.predict_image, encoder=encoder, device=device)
        else:
            model = TrialPredictor(payload, device)
            infer = partial(predict_trial, model=model, encoder=encoder, device=device, preprocess=full_frame_views)
        for path in paths[:5]:
            infer(path)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        scores, maps, times = [], [], []
        for path in paths:
            begin = perf_counter()
            score, heatmap = infer(path)
            torch.cuda.synchronize(device)
            times.append(1000 * (perf_counter() - begin))
            scores.append(score)
            maps.append(heatmap)
        peak = torch.cuda.max_memory_allocated(device)
        del model, infer
        scores = np.concatenate(scores)
        if reference_scores is None:
            reference_scores = scores
        elif not np.array_equal(reference_scores, scores):
            raise ValueError('The detail bank changed image scores')
        metrics = evaluate_predictions(data['labels'], data['masks'], scores, np.concatenate(maps), device)
        report[label] = dict(bank_bytes=len(payload), bank_sha256=sha256(payload).hexdigest(),
                             scores_sha256=sha256(scores.tobytes()).hexdigest(),
                             p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                             peak_allocated_bytes=peak, **metrics)
        print(f'{label}: small PRO@5={metrics["small_aupro_05"]:.4f}', flush=True)
    name = 'comparison.json' if detail_path.stem == 'detail448' else f'{detail_path.stem}-comparison.json'
    save_json(detail_path.parent / name, report)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('baseline', 'detail', 'evaluate', 'registered', 'evaluate-registered',
                                          'tiled', 'evaluate-tiled'))
    parser.add_argument('categories', nargs='+')
    args = parser.parse_args()
    device = start_device()
    encoder = encoders(METHOD, device, ROOT / 'models/encoders-lossless', low_memory=True)
    for category in args.categories:
        data = load_visa_split(category)
        folder = OUTPUT / category
        base_path = folder / 'fine-context.zip'
        detail_path = folder / 'detail448.zip'
        print(f'{category} {args.phase}', flush=True)
        if args.phase == 'baseline':
            array_save(base_path, baseline(data['splits'], encoder, device))
        elif args.phase == 'detail':
            array_save(detail_path, fit_detail(base_path.read_bytes(), data['splits'], encoder[0], device))
        elif args.phase == 'registered':
            from registered_context import fit_registered
            array_save(folder / 'registered.zip', fit_registered(base_path.read_bytes(), data['splits']))
        elif args.phase == 'tiled':
            from tile_context import fit_tiles
            array_save(folder / 'tiled.zip', fit_tiles(base_path.read_bytes(), data['splits']['calibration']['paths'],
                                                       encoder[1], device))
        elif args.phase.startswith('evaluate-'):
            variant = args.phase.removeprefix('evaluate-')
            evaluate(category, data, encoder, device, base_path, folder / f'{variant}.zip')
        else:
            evaluate(category, data, encoder, device, base_path, detail_path)


if __name__ == '__main__':
    main()
