"""Refit the team's model recipes and compare them on Magnetic Tile Defect."""

import argparse
import gc
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_LZMA, ZIP_STORED, ZipFile

from predict import Predictor, encoders, predict_compact, predict_path, start_device

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from advanced import GRIDS, HEADS, RECIPES, compact_wrn_embeddings, encode_dino, encode_tensors, moments
from benchmark import Localization, coreset, measure
from benchmark_compact import ARCHIVE
from benchmark_ensemble import METHODS as ENSEMBLE_METHODS
from benchmark_ensemble import assemble, replacement_heads
from compression import fit_bank
from dual_head import DENSE, IMAGE
from experiment import Scorer, array_save
from fast_inference import ordered_prefetch
from foundation_heads import FoundationHeads, fit as fit_foundation
from optimize_banks import repack_npz, write_member
from patchcore_budget.io import sha256
from patchcore_budget.metrics import binary_auroc
from raw_scores import CosineBank, batches, full_frame_views
from score_tuning import calibrate
from search_50 import METHOD, TrialPredictor, extra_components, fuse, normal_parameters
from search_50 import package as package_trial
from search_50 import predict_trial, save_json, scorer_components

HISTORIC = ('dino-deep', 'dino-two', 'hybrid-compact-mid', 'hybrid-compact-deep',
            'hybrid25', 'hybrid-agreement')
SINGLE = {'wrn-fp32-740': 'uint4-32k-cal', 'uint4-32k-cal': 'uint4-32k-cal', 'robust-11': 'robust-11'}
TRIALS = {'fine-context': ('compact', 'fine-context'),
          'fine-context-packed': ('compact', 'fine-context'),
          'coreset-coarse-dino-consensus': ('coreset-coarse', 'dino-consensus'),
          'compact-subspace-residual': ('compact', 'subspace-residual')}
ALL_MODELS = (*SINGLE, 'dual-fusion25', *HISTORIC, 'hybrid-agreement-compact',
              *(name for name in ENSEMBLE_METHODS if name != 'compact'), *TRIALS)


def dataset(root):
    manifest_path = root / 'manifest.json'
    metadata = json.loads(manifest_path.read_text())
    paths = {}
    for split in ('build', 'calibration', 'test'):
        paths[split] = [root / row['path'] for row in metadata['records'] if row['split'] == split]
    records = [row for row in metadata['records'] if row['split'] == 'test']
    return paths, records, sha256(manifest_path)


def test_masks(root, records):
    masks = np.zeros((len(records), 224, 224), dtype=bool)
    labels = np.asarray([row['label'] for row in records])
    valid = np.ones(len(records), dtype=bool)
    for index, row in enumerate(records):
        if row['label']:
            with Image.open(root / row['mask']) as image:
                masks[index] = np.asarray(image.convert('L').resize((224, 224), Image.Resampling.NEAREST)) > 0
                if not masks[index].any():
                    if np.asarray(image.convert('L')).any():
                        raise ValueError(f'Anomaly mask vanished during resize: {row["mask"]}')
                    valid[index] = False
    return labels, masks, valid


def sample_pools(paths, encoder, device):
    ids = {}
    pools = {}
    for head, limit in zip(HEADS, (8192, 32768, 16384, 16384), strict=True):
        total = len(paths) * GRIDS[head] ** 2
        ids[head] = np.sort(np.random.default_rng(0).choice(total, min(total, limit), replace=False))
        pools[head] = torch.empty((len(ids[head]), 512 if head in ('fine', 'coarse') else 384), device=device)

    def prepare(block):
        wrn, dino = zip(*(full_frame_views(path) for path in block), strict=True)
        return torch.stack(wrn), torch.stack(dino)

    offset = 0
    for low, high in ordered_prefetch(batches(paths, 6), prepare, workers=3):
        wrn, dino = encoder
        features = (*compact_wrn_embeddings(encode_tensors(low, wrn, device, True)),
                    *encode_dino(high, dino, device))
        for head, values in zip(HEADS, features, strict=True):
            block = GRIDS[head] ** 2
            start, end = offset * block, (offset + len(low)) * block
            lo, hi = np.searchsorted(ids[head], (start, end))
            take = torch.as_tensor(ids[head][lo:hi] - start, device=device)
            pools[head][lo:hi] = values.index_select(0, take)
        offset += len(low)
    if offset != len(paths):
        raise ValueError('Incomplete normal feature pool')
    return pools


def make_base(pools):
    result = {}
    for head, features in pools.items():
        wrn = head in ('fine', 'coarse')
        selected = coreset(features, min(len(features), 740 if wrn else 1024), 0)
        result[head] = fit_bank(features, selected, 4, unsigned=wrn).serialize()
        if head == 'coarse':
            result['wrn-fp32-740'] = fit_bank(features, selected, 32).serialize()
            # Legacy signed INT4 on the smaller, 8,192-patch pool.
            small = features[::4]
            legacy = coreset(small, min(len(small), 740), 0)
            result['robust-11'] = fit_bank(small, legacy, 4).serialize()
    return result


def add_spatial(payload, scores):
    center, scale = calibrate(scores)
    stats = F.avg_pool2d(torch.stack((center, scale)).reshape(1, 2, 28, 28), 2, 2)[0]
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        fields = dict(archive)
    fields['cal_center'], fields['cal_scale'] = stats.cpu().numpy().astype(np.float16)
    buffer = BytesIO()
    np.savez(buffer, **fields)
    return buffer.getvalue()


def scorers_for(raw_banks, device):
    scorers = {('fine', None): Scorer(raw_banks['fine'], DENSE, device, (56, 56)),
               ('coarse', None): Scorer(raw_banks['coarse'], IMAGE, device, (28, 28))}
    scorers.update({(head, None): CosineBank(raw_banks[head], device, npz=True) for head in ('mid', 'deep')})
    scorers.update({('coarse', name): Scorer(raw_banks[name], SINGLE[name], device, (28, 28))
                    for name in ('wrn-fp32-740', 'robust-11')})
    return scorers


def scores_on(paths, encoder, scorers, foundation, device):
    raw = {key: [] for key in scorers}
    extra = {head: [] for head in foundation.active}
    for low, high in ordered_prefetch(paths, full_frame_views, workers=3):
        wrn, dino = encoder
        fine, coarse = compact_wrn_embeddings(encode_tensors(low.unsqueeze(0), wrn, device, True))
        mid, deep = encode_dino(high.unsqueeze(0), dino, device)
        features = dict(zip(HEADS, (fine, coarse, mid, deep), strict=True))
        for key, scorer in scorers.items():
            head = key[0]
            rows = features[head]
            raw[key].append(scorer.raw(rows) if head in ('fine', 'coarse') else scorer.scores(rows))
        for head, rows in foundation.scores(mid, deep).items():
            extra[head].append(rows)
    return ({key: torch.cat(parts) for key, parts in raw.items()},
            {key: torch.cat(parts) for key, parts in extra.items()})


def zip_payload(members):
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        for name, content, codec in members:
            write_member(archive, name, content, codec)
    return stream.getvalue()


def serialize_hybrid(method, raw_banks, calibration, scorers, *, compact):
    recipe = RECIPES[method]
    fit = moments(calibration, recipe, scorers) if calibration is not None else {}
    stats = BytesIO()
    np.savez_compressed(stats, **fit)
    members = []
    for head in recipe.heads:
        data = raw_banks[head]
        if compact:
            members.append((f'{head}.npz.xz', repack_npz(data), ZIP_STORED))
        elif head in ('mid', 'deep'):
            members.append((f'{head}.bank', zip_payload([('bank.npz', data, ZIP_LZMA)]), ZIP_STORED))
        else:
            members.append((f'{head}.bank', data, ZIP_LZMA))
    members.extend((('normal.npz', stats.getvalue(), ZIP_STORED),
                    ('recipe.json', json.dumps(dict(method=method, preprocessing='full-frame')).encode(), ZIP_STORED)))
    return zip_payload(members)


def serialize_one(raw, variant):
    return zip_payload([('bank.npz', raw, ZIP_LZMA),
                        ('scorer.json', json.dumps(dict(variant=variant)).encode(), ZIP_STORED)])


def load_model(name, payload, device):
    if name in SINGLE:
        with ZipFile(BytesIO(payload)) as archive:
            return Scorer(archive.read('bank.npz'), SINGLE[name], device, (28, 28))
    if name in TRIALS:
        return TrialPredictor(payload, device)
    method = name if name in (*HISTORIC, 'dual-fusion25') else METHOD
    return Predictor(payload, method, device)


def rebuild(args, device, encoder, paths):
    with measure(device) as fit_memory:
        pools = sample_pools(paths['build'], encoder, device)
        raw_banks = make_base(pools)
        foundation_fields = fit_foundation(paths['build'], encoder[1], device,
                                           load_image=lambda p: full_frame_views(p, need_wrn=False)[1])
        foundation = FoundationHeads(foundation_fields, device)
        seed_pack = serialize_hybrid(METHOD, raw_banks, None, None, compact=True)
        changed, alternatives, clustering = replacement_heads(seed_pack, pools, ENSEMBLE_METHODS, device)
        del pools
        scorers = scorers_for(raw_banks, device)
        scorers.update(alternatives)
    print('Finished normal-only bank and foundation fitting', flush=True)
    calibrated, foundation_cal = scores_on(paths['calibration'], encoder, scorers, foundation, device)
    raw_banks['coarse'] = add_spatial(raw_banks['coarse'], calibrated['coarse', None])
    raw_banks['wrn-fp32-740'] = add_spatial(raw_banks['wrn-fp32-740'], calibrated['coarse', 'wrn-fp32-740'])
    scorers['coarse', None] = Scorer(raw_banks['coarse'], IMAGE, device, (28, 28))
    scorers['coarse', 'wrn-fp32-740'] = Scorer(raw_banks['wrn-fp32-740'], IMAGE, device, (28, 28))
    normal = {head: calibrated[head, None] for head in HEADS}
    base_scorers = {head: scorers[head, None] for head in HEADS}
    payloads = {name: serialize_hybrid(name, raw_banks, normal, base_scorers, compact=False) for name in HISTORIC}
    both = serialize_hybrid(METHOD, raw_banks, normal, base_scorers, compact=True)
    payloads['hybrid-agreement-compact'] = both
    payloads.update({name: serialize_one(raw_banks['coarse' if name == 'uint4-32k-cal' else name], variant)
                     for name, variant in SINGLE.items()})
    relative_scale = base_scorers['fine'].map_values(normal['fine']).std().clamp_min(1e-6) / +        base_scorers['coarse'].map_values(normal['coarse']).std().clamp_min(1e-6)
    payloads['dual-fusion25'] = zip_payload([
        ('dense.npz', raw_banks['fine'], ZIP_LZMA), ('image.npz', raw_banks['coarse'], ZIP_LZMA),
        ('normal-scales.json', json.dumps(relative_scale.item()).encode(), ZIP_STORED)])
    original = Predictor(both, METHOD, device)
    for name, overrides in ENSEMBLE_METHODS.items():
        if overrides:
            payloads[name] = assemble(both, changed, overrides, calibrated, original, alternatives)
    extra_params = {name: normal_parameters(rows) for name, rows in foundation_cal.items()}
    for name, (bank, policy) in TRIALS.items():
        source = both if bank == 'compact' else payloads[bank]
        payload = package_trial(source, foundation_fields, extra_params, policy)
        payloads[name] = package_execution(payload, {'packed_dino': True}) if name.endswith('-packed') else payload
    assert set(payloads) == set(ALL_MODELS)
    for name, payload in payloads.items():
        array_save(args.output / 'banks' / f'{name}.zip', payload)
    print(f'Calibrated all {len(payloads)} configurations. Scoring {len(paths["test"])} test images.', flush=True)
    raw, extras = scores_on(paths['test'], encoder, scorers, foundation, device)
    return payloads, raw, extras, dict(build=fit_memory, clustering=clustering)


def package_execution(payload, option):
    from optimize_execution import package

    return package(payload, option)


def member_raw(name, raw):
    if name in SINGLE:
        return raw['coarse', None if name == 'uint4-32k-cal' else name]
    if name in TRIALS:
        name = TRIALS[name][0]
    changes = ENSEMBLE_METHODS.get(name, {})
    return {head: raw[head, changes.get(head)] for head in HEADS}


def compute(model, name, raw, extras):
    if name in SINGLE:
        return model.output(raw, (224, 224))
    if name not in TRIALS:
        return model.predict(raw)
    images, maps = scorer_components(model, raw, (224, 224))
    for head, values in model.parameters.items():
        images[head], maps[head] = extra_components(extras[head], values, (224, 224))
    return fuse(model.policy, images, maps)


def quality(args, device, encoder, paths, records, signature):
    labels, masks, valid = test_masks(args.data, records)
    payloads, raw, extras, build = rebuild(args, device, encoder, paths)
    localization = Localization(masks[valid]).on_device(device)
    localization_indices = torch.as_tensor(np.flatnonzero(valid), device=device)
    results = []
    for name in ALL_MODELS:
        payload = payloads[name]
        model = load_model(name, payload, device)
        image, maps = compute(model, name, member_raw(name, raw), extras)
        image = torch.as_tensor(image).cpu().numpy()
        eligible_maps = torch.as_tensor(maps, device=device).index_select(0, localization_indices)
        result = dict(model=name, bank_bytes=len(payload), image_auroc=binary_auroc(labels, image),
                      **localization.evaluate_device(eligible_maps))
        results.append(result)
        print(f'{name}: image AUC {100 * result["image_auroc"]:.2f}; small PRO {100 * result["small_aupro_05"]:.2f}',
              flush=True)
        del model, image, maps, eligible_maps
    save_json(args.output / 'quality.json', dict(manifest_sha256=signature, build_images=len(paths['build']),
              calibration_images=len(paths['calibration']), test_images=len(labels), defective=int(labels.sum()),
              localization_images=int(valid.sum()), empty_mask_paths=[row['path'] for row, ok in zip(records, valid)
                                                                           if not ok],
              build_measurements=build, results=results))


def infer(path, name, model, encoder, device):
    if name in TRIALS:
        return predict_trial(path, model, encoder, device, preprocess=full_frame_views)
    wrn, dino = encoder
    if name in SINGLE:
        low, _ = full_frame_views(path, need_dino=False)
        _, features = compact_wrn_embeddings(encode_tensors(low.unsqueeze(0), wrn, device, True))
        return model.output(model.raw(features), (224, 224))
    need_wrn = any(head in model.heads for head in ('fine', 'coarse'))
    need_dino = any(head in model.heads for head in ('mid', 'deep'))
    if name == 'hybrid-agreement-compact' or name in ENSEMBLE_METHODS:
        return predict_compact(path, model, wrn, dino, device, preprocess=full_frame_views)
    return predict_path(path, model, wrn if need_wrn else None, dino if need_dino else None, device,
                        preprocess=full_frame_views)


def profile(args, device, paths, signature):
    sample = [paths['test'][i] for i in np.linspace(0, len(paths['test']) - 1, 10, dtype=int)]
    results = []
    fine_reference = None
    for name in ALL_MODELS:
        gc.collect()
        torch.cuda.empty_cache()
        previous_vram = torch.cuda.memory_allocated(device)
        payload = (args.output / 'banks' / f'{name}.zip').read_bytes()
        topology = 'wrn-only' if name in (*SINGLE, 'dual-fusion25') else name if name in HISTORIC else METHOD
        encoder = encoders(topology, device, ARCHIVE, low_memory=name != 'hybrid-agreement')
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated(device)
        model = load_model(name, payload, device)
        bank_vram = torch.cuda.memory_allocated(device) - before
        for path in sample[:3]:
            infer(path, name, model, encoder, device)
        latency = []
        fine_outputs = []
        with measure(device) as memory:
            for path in sample:
                start = perf_counter()
                image, heatmap = infer(path, name, model, encoder, device)
                torch.cuda.synchronize(device)
                latency.append(1000 * (perf_counter() - start))
                if not all(np.isfinite(torch.as_tensor(value).cpu().numpy()).all() for value in (image, heatmap)):
                    raise ValueError(f'Nonfinite prediction for {name}')
                if name in ('fine-context', 'fine-context-packed'):
                    fine_outputs.append((image.copy(), heatmap.copy()))
        if name == 'fine-context':
            fine_reference = fine_outputs
        if name == 'fine-context-packed':
            if fine_reference is None or any(
                    not np.array_equal(left, right)
                    for original, optimized in zip(fine_reference, fine_outputs, strict=True)
                    for left, right in zip(original, optimized, strict=True)):
                raise ValueError('Fine-Context execution variants differ on the transfer dataset')
        results.append(dict(model=name, bank_bytes=len(payload), bank_vram_bytes=bank_vram,
                            vram_before_encoders_bytes=previous_vram,
                            images=len(sample), p50_ms=float(np.median(latency)),
                            p95_ms=float(np.percentile(latency, 95)), **memory))
        print(f'{name}: {memory["vram_peak_bytes"] / 2**20:.2f} MiB peak CUDA allocation', flush=True)
        del model, encoder, image, heatmap
    save_json(args.output / 'profile.json', dict(gpu=torch.cuda.get_device_name(device),
              torch=torch.__version__, manifest_sha256=signature, checked_execution_pairs=len(sample),
              results=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('quality', 'profile'), default='quality')
    args = parser.parse_args()
    data, entries, fingerprint = dataset(args.data)
    with torch.inference_mode():
        device = start_device()
        if args.phase == 'quality':
            quality(args, device, encoders(METHOD, device, ARCHIVE, low_memory=True), data, entries, fingerprint)
        else:
            profile(args, device, data, fingerprint)
