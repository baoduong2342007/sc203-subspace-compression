"""Compare 50 distinct bank and scoring combinations on MVTec AD."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_STORED, ZipFile

from predict import Predictor, encoders, predict_compact, start_device

import numpy as np
import torch

from advanced import HEADS, compact_wrn_embeddings, encode_dino, encode_tensors, smooth, views
from balanced_maps import adjust_scores
from benchmark import Localization, measure
from benchmark_compact import ARCHIVE, test_split
from benchmark_ensemble import raw_split, save_json, splits, variant_payload
from experiment import array_save
from foundation_heads import FoundationHeads, GRID, npz_bytes
from optimize_banks import write_member
from patchcore_budget.metrics import binary_auroc
from robust_maps import image_score
from raw_scores import full_frame_sizes
from deployment import features_from_layers
from summarize import CATEGORIES

BANKS = ('compact', 'coreset-coarse', 'lloyd-coarse', 'emeans-coarse', 'mix-coarse',
         'mix-fine', 'mix-wrn', 'mix-dino', 'mix-coarse-dino', 'mix-all')
POLICIES = {
    'fine-context': ((.50, .30, .20), (.40, .20, .40), ()),
    'dino-consensus': ((.45, .20, .20), (.30, .24, .37), ()),
    'spatial-retrieval': ((.40, .20, .25, .15), (.30, .19, .43, .08), ('spatial',)),
    'subspace-residual': ((.44, .23, .23, .10), (.32, .20, .43, .05), ('subspace',)),
    'retrieval-plus-subspace': ((.39, .22, .21, .10, .08), (.35, .17, .36, .07, .05),
                                ('spatial', 'subspace')),
}
METRICS = ('image_auroc', 'small_aupro_05', 'aupro_05', 'aupro_30')
REFERENCE = 'hybrid-compact'
METHOD = 'hybrid-agreement'


def trial_id(bank, policy):
    return f'{bank}__{policy}'


def load_payloads(args, category):
    return {bank: variant_payload(args.ensemble, bank, category) for bank in BANKS}


def unique_heads(payloads, models):
    keys, scorers = {}, {}
    for bank, payload in payloads.items():
        with ZipFile(BytesIO(payload)) as archive:
            for head in HEADS:
                name = f'{head}.npz.xz'
                key = sha256(archive.read(name)).hexdigest()
                keys[bank, head] = key
                if key != keys['compact', head]:
                    scorers.setdefault((head, key), models[bank].scorers[head])
    return keys, scorers


def cache(args, device, encoder):
    for category in args.categories:
        target = args.output / 'raw' / f'{category}.npz'
        paths, ids, fingerprint = test_split(args.cache, args.data, category)
        payloads = load_payloads(args, category)
        signatures = {bank: sha256(payload).hexdigest() for bank, payload in payloads.items()}
        if target.exists():
            with np.load(target, allow_pickle=False) as saved:
                tag = json.loads(saved['meta'].item())
                if tag['signatures'] == signatures and tag['fingerprint'] == fingerprint:
                    print(f'{category}: reused cached scores', flush=True)
                    continue
        models = {bank: Predictor(payload, METHOD, device) for bank, payload in payloads.items()}
        keys, replacement = unique_heads(payloads, models)
        names = {bank: {head: keys[bank, head] for head in HEADS} for bank in BANKS}
        meta = dict(signatures=signatures, fingerprint=fingerprint, ids=ids, names=names)
        fields = {'meta': json.dumps(meta)}
        normal = splits(args.cache, args.data, category)['calibration']
        for split, images in (('normal', normal), ('test', paths)):
            raw = raw_split(images, encoder, models['compact'], replacement, device)
            for (head, key), scores in raw.items():
                fields[f'{split}_{head}_{key or keys["compact", head]}'] = scores.cpu().numpy()
            del raw
        stream = BytesIO()
        np.savez(stream, **fields)
        array_save(target, stream.getvalue())
        print(f'{category}: {len(paths)} test images, {len(replacement) + 4} unique bank heads', flush=True)
        del models, replacement


def partition(ids):
    groups = {}
    for index, name in enumerate(ids):
        folder = name.replace('\\', '/').rsplit('/', 1)[0]
        groups.setdefault(folder, []).append(index)
    selection, heldout = [], []
    for group, indices in sorted(groups.items()):
        ordered = sorted(indices, key=lambda index: sha256(f'sc203-50:{ids[index]}'.encode()).digest())
        (first, second) = (selection, heldout) if len(selection) <= len(heldout) else (heldout, selection)
        first.extend(ordered[::2])
        second.extend(ordered[1::2])
    return np.array(sorted(selection)), np.array(sorted(heldout))


def normal_parameters(normal):
    adjusted = adjust_scores(normal, (GRID, GRID), 19, .30)
    image = image_score(normal, 10)
    q50, q90 = torch.quantile(image, image.new_tensor([.50, .90]))
    return np.array([q50.item(), max((q90 - q50).item(), 1e-5),
                     adjusted.std().clamp_min(1e-5).item()], dtype=np.float32)


def extra_components(raw, parameters, size):
    center, scale, dispersion = parameters
    values = adjust_scores(raw, (GRID, GRID), 19, .30) / float(dispersion)
    score = (image_score(raw, 10) - float(center)) / float(scale)
    return score, smooth(values, GRID, size, 4.)


def weighted(weights, values):
    result = 0.
    for weight, value in zip(weights, values, strict=True):
        result = result + weight * value
    return result


def fuse(policy, images, maps):
    map_weights, image_weights, extras = POLICIES[policy]
    selected_images = [images[head] for head in ('coarse', 'mid', 'deep', *extras)]
    selected_maps = [maps[head] for head in ('fine', 'mid', 'deep', *extras)]
    image = weighted(image_weights, selected_images)
    heatmap = weighted(map_weights, selected_maps)
    if policy == 'dino-consensus':
        image = image + .09 * torch.minimum(images['mid'], images['deep'])
        heatmap = heatmap + .15 * torch.minimum(maps['mid'], maps['deep'])
    return image, heatmap


def package(payload, foundation, parameters, policy):
    extras = POLICIES[policy][2]
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as base, ZipFile(output, 'w') as target:
        for member in base.infolist():
            write_member(target, member.filename, base.read(member), member.compress_type)
        spec = dict(policy=policy, calibration={head: parameters[head].tolist() for head in extras})
        write_member(target, 'trial.json', json.dumps(spec).encode(), ZIP_STORED)
        if extras:
            fields = {}
            if 'subspace' in extras:
                fields.update({name: foundation[name] for name in ('center', 'basis')})
            if 'spatial' in extras:
                fields['positions'] = foundation['positions']
            write_member(target, 'foundation.npz', npz_bytes(fields), ZIP_STORED)
    return output.getvalue()


def scorer_components(model, raw, size):
    images = {head: model.image_head(head, raw[head]) for head in model.recipe.image}
    maps = {head: model.map_head(head, raw[head], size) for head in model.recipe.maps}
    return images, maps


def trial_metrics(image, maps, labels, evaluator, bank_bytes):
    return dict(bank_bytes=bank_bytes, image_auroc=binary_auroc(labels, image.cpu().numpy()),
                **evaluator.evaluate_device(maps))


def finalists(output):
    return json.loads((output / 'finalists.json').read_text())['trials']


def evaluate(args, device):
    final = args.phase == 'evaluate'
    wanted = finalists(args.output) if final else [
        trial_id(bank, policy) for bank in BANKS for policy in POLICIES]
    for category in args.categories:
        destination = args.output / args.phase / f'{category}.json'
        payloads = load_payloads(args, category)
        with (np.load(args.output / 'raw' / f'{category}.npz', allow_pickle=False) as stored,
              np.load(args.output / 'foundation-raw' / f'{category}.npz', allow_pickle=False) as extra,
              np.load(args.output / 'foundation-banks' / f'{category}.npz', allow_pickle=False) as foundation,
              np.load(args.cache / category / 'test.npz', allow_pickle=False) as original):
            meta, extra_meta = (json.loads(archive['meta'].item()) for archive in (stored, extra))
            if (meta['ids'] != extra_meta['ids'] or meta['ids'] != original['image_ids'].tolist()
                    or meta['fingerprint'] != extra_meta['fingerprint']
                    or meta['signatures'] != {bank: sha256(p).hexdigest() for bank, p in payloads.items()}):
                raise ValueError(f'Stale image or checkpoint cache for {category}')
            selection, heldout = partition(meta['ids'])
            if final:
                selections = {'heldout': heldout, 'all': np.arange(len(meta['ids']))}
            else:
                selections = {'selection': selection}
            masks, labels = original['masks'], original['labels']
            size = masks.shape[1:]
            full_results = {}
            parameters = {head: normal_parameters(torch.as_tensor(extra[f'normal_{head}'], device=device))
                          for head in ('subspace', 'spatial')}
            for split, indices in selections.items():
                chosen_labels = labels[indices]
                if len(np.unique(chosen_labels)) != 2:
                    raise ValueError(f'{category}/{split} needs both labels')
                evaluator = Localization(masks[indices]).on_device(device)
                prior_images, prior_maps = {}, {}
                for head, values in parameters.items():
                    raw = torch.as_tensor(extra[f'test_{head}'][indices], device=device)
                    prior_images[head], prior_maps[head] = extra_components(raw, values, size)
                results = {}
                for bank in BANKS:
                    policies = [p for p in POLICIES if trial_id(bank, p) in wanted]
                    if not policies and bank != 'compact':
                        continue
                    model = Predictor(payloads[bank], METHOD, device)
                    raw = {head: torch.as_tensor(stored[f'test_{head}_{key}'][indices], device=device)
                           for head, key in meta['names'][bank].items()}
                    images, maps = scorer_components(model, raw, size)
                    images.update(prior_images)
                    maps.update(prior_maps)
                    if bank == 'compact':
                        image = weighted(model.recipe.image.values(), [images[h] for h in model.recipe.image])
                        heatmap = weighted(model.recipe.maps.values(), [maps[h] for h in model.recipe.maps])
                        results[REFERENCE] = trial_metrics(image, heatmap, chosen_labels, evaluator, len(payloads[bank]))
                        del image, heatmap
                    for policy in policies:
                        name = trial_id(bank, policy)
                        payload = package(payloads[bank], foundation, parameters, policy)
                        image, heatmap = fuse(policy, images, maps)
                        results[name] = trial_metrics(image, heatmap, chosen_labels, evaluator, len(payload))
                        if final and split == 'heldout':
                            array_save(args.output / 'final-banks' / name / f'{category}.zip', payload)
                        del image, heatmap
                    del model, raw, images, maps
                full_results[split] = dict(images=len(indices), trials=results)
                del evaluator, prior_images, prior_maps
        save_json(destination, dict(category=category, fingerprint=meta['fingerprint'], results=full_results))
        print(f'{category}: {len(wanted)} trials, {args.phase}', flush=True)


def aggregate_categories(output, phase, split):
    rows = [json.loads((output / phase / f'{category}.json').read_text())
            for category in CATEGORIES]
    groups = [row['results'][split]['trials'] for row in rows]
    if any(group.keys() != groups[0].keys() for group in groups):
        raise ValueError('The recorded trial sets differ across classes')
    return dict(images=sum(row['results'][split]['images'] for row in rows),
                trials={trial: {key: float(np.mean([group[trial][key] for group in groups]))
                                for key in ('bank_bytes', *METRICS)} for trial in groups[0]})


def select(output):
    summary = aggregate_categories(output, 'select', 'selection')
    scores = summary['trials']
    baseline = scores[REFERENCE]

    def rank(name):
        row = scores[name]
        delta = [row[metric] - baseline[metric] for metric in METRICS[:2]]
        return min(delta), sum(delta), row['aupro_30'], -row['bank_bytes']

    ranked = sorted((key for key in scores if key != REFERENCE), key=rank, reverse=True)
    if len(ranked) != 50:
        raise ValueError('Expected 50 distinct configurations')
    reduced = [name for name in ranked if scores[name]['bank_bytes'] < baseline['bank_bytes']]
    chosen = [ranked[0]]
    if reduced and reduced[0] not in chosen:
        chosen.append(reduced[0])
    for name in ranked:
        if len(chosen) == 3:
            break
        if name not in chosen and name.split('__')[1] not in {trial.split('__')[1] for trial in chosen}:
            chosen.append(name)
    save_json(output / 'finalists.json', dict(trials=chosen, ranking=ranked, selection=summary))
    print('Selected from development split:', ', '.join(chosen), flush=True)


class TrialPredictor(Predictor):
    def __init__(self, payload, device):
        with ZipFile(BytesIO(payload)) as archive:
            trial = json.loads(archive.read('trial.json'))
            execution = trial.get('execution', {})
            self.detail448 = trial.get('detail448', False)
            if self.detail448 and json.loads(archive.read('recipe.json')).get('preprocessing') != 'full-frame':
                raise ValueError('The 448px detail bank requires full-frame preprocessing')
            super().__init__(payload, METHOD, device, packed_dino=execution.get('packed_dino', False),
                             fine_grid=112 if self.detail448 else 56)
            self.interpolation_channels = execution.get('interpolation_channels', 32)
            self.policy = trial['policy']
            self.parameters = trial['calibration']
            self.tile_calibration = None
            if 'tile-calibration.npz' in archive.namelist():
                from tile_context import TileCalibration
                self.tile_calibration = TileCalibration(archive.read('tile-calibration.npz'), device)
            extras = POLICIES[self.policy][2]
            if extras:
                with np.load(BytesIO(archive.read('foundation.npz')), allow_pickle=False) as fields:
                    self.foundation = FoundationHeads(fields, device, extras)
            else:
                self.foundation = None


def predict_trial(path, model, encoder, device, *, preprocess=views):
    wrn, dino = encoder
    if model.detail448:
        low, high, detail = full_frame_sizes(path, (224, 392, 448))
        layers = encode_tensors(low.unsqueeze(0), wrn, device, True)
        coarse = features_from_layers({'layer2': layers['layer2']})
        del layers
        fine = compact_wrn_embeddings(encode_tensors(detail.unsqueeze(0), wrn, device, True),
                                      model.interpolation_channels)[0]
    else:
        low, high = preprocess(path)
        fine, coarse = compact_wrn_embeddings(encode_tensors(low.unsqueeze(0), wrn, device, True),
                                              model.interpolation_channels)
    raw = {head: model.raw_head(head, rows) for head, rows in (('fine', fine), ('coarse', coarse))}
    del fine, coarse
    mid, deep = encode_dino(high.unsqueeze(0), dino, device)
    raw.update(mid=model.raw_head('mid', mid), deep=model.raw_head('deep', deep))
    additional = {} if model.foundation is None else model.foundation.scores(mid, deep)
    del mid, deep
    size = (224, 224)
    images, maps = scorer_components(model, raw, size)
    for head, rows in additional.items():
        images[head], maps[head] = extra_components(rows, model.parameters[head], size)
    image, heatmap = fuse(model.policy, images, maps)
    if model.tile_calibration is not None:
        heatmap = model.tile_calibration.combine(path, model, dino, device, heatmap)
    return image.cpu().numpy(), heatmap.cpu().numpy()


def profile(args, device, encoder):
    screen = args.phase == 'profile-screen'
    results = []
    for category in args.categories:
        paths, _, _ = test_split(args.cache, args.data, category)
        sample = [paths[index] for index in np.linspace(0, len(paths) - 1, 4 if screen else 8, dtype=int)]
        if screen:
            names = [trial_id(bank, policy) for bank in BANKS for policy in POLICIES]
            with (np.load(args.output / 'foundation-banks' / f'{category}.npz', allow_pickle=False) as model,
                  np.load(args.output / 'foundation-raw' / f'{category}.npz', allow_pickle=False) as raw):
                fields = dict(model)
                parameters = {head: normal_parameters(torch.as_tensor(raw[f'normal_{head}'], device=device))
                              for head in ('subspace', 'spatial')}
            payloads = load_payloads(args, category)
        else:
            names = finalists(args.output)
        for name in (REFERENCE, *names):
            before = torch.cuda.memory_allocated(device)
            if name == REFERENCE:
                payload = variant_payload(args.ensemble, 'compact', category)
                model = Predictor(payload, METHOD, device)
                infer = lambda path: predict_compact(path, model, *encoder, device)
            else:
                if screen:
                    bank, policy = name.split('__')
                    payload = package(payloads[bank], fields, parameters, policy)
                else:
                    payload = (args.output / 'final-banks' / name / f'{category}.zip').read_bytes()
                model = TrialPredictor(payload, device)
                infer = lambda path: predict_trial(path, model, encoder, device)
            resident = torch.cuda.memory_allocated(device) - before
            for path in sample[:2 if screen else 3]:
                infer(path)
            timing = []
            with measure(device) as memory:
                for path in sample:
                    start = perf_counter()
                    scores, maps = infer(path)
                    torch.cuda.synchronize(device)
                    timing.append(1000 * (perf_counter() - start))
                    if not np.isfinite(scores).all() or not np.isfinite(maps).all():
                        raise ValueError(f'Nonfinite prediction for {name}')
            results.append(dict(category=category, trial=name, bank_bytes=len(payload), resident_bytes=resident,
                                p50_ms=float(np.median(timing)), images=len(sample), **memory))
            del model, infer
            torch.cuda.empty_cache()
        print(f'{category}: measured actual inference for {len(names) + 1} models', flush=True)
    filename = 'profile-screen.json' if screen else 'profile.json'
    save_json(args.output / filename, dict(gpu=torch.cuda.get_device_name(device), rows=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--ensemble', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument('--phase', choices=('cache', 'select', 'rank', 'evaluate', 'profile', 'profile-screen'),
                        default='cache')
    args = parser.parse_args()
    if args.phase == 'rank':
        select(args.output)
        return
    with torch.inference_mode():
        device = start_device()
        if args.phase in ('select', 'evaluate'):
            evaluate(args, device)
        else:
            encoder = encoders(METHOD, device, ARCHIVE, low_memory=True)
            if args.phase == 'cache':
                cache(args, device, encoder)
            else:
                profile(args, device, encoder)


if __name__ == '__main__':
    main()
