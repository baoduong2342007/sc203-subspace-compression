"""Measure exact execution changes on the deployed Fine-Context checkpoints."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from predict import Predictor, encoders, start_device

import numpy as np
import torch

from advanced import compact_wrn_embeddings, encode_dino, encode_tensors, views
from benchmark import measure
from benchmark_compact import ARCHIVE, test_split
from experiment import array_save
from fast_inference import ordered_prefetch
from optimize_banks import write_member
from search_50 import METHOD, TrialPredictor, predict_trial, save_json
from summarize import CATEGORIES

OPTIONS = {
    'original': {},
    'tile16': {'interpolation_channels': 16},
    'packed': {'packed_dino': True},
    'tile16-packed': {'interpolation_channels': 16, 'packed_dino': True},
}


def package(payload, option):
    if not option:
        return payload
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as base, ZipFile(output, 'w') as bank:
        for info in base.infolist():
            content = base.read(info)
            if info.filename == 'trial.json':
                recipe = json.loads(content)
                recipe['execution'] = option
                content = json.dumps(recipe, separators=(',', ':')).encode()
            write_member(bank, info.filename, content, info.compress_type)
    return output.getvalue()


def profile(args, device, encoder):
    rows = []
    for category in CATEGORIES:
        inputs, _, _ = test_split(args.cache, args.data, category)
        paths = [inputs[i] for i in np.linspace(0, len(inputs) - 1, 8, dtype=int)]
        payload = (args.source / f'{category}.zip').read_bytes()
        for variant, option in OPTIONS.items():
            torch.cuda.empty_cache()
            before = torch.cuda.memory_allocated(device)
            model = TrialPredictor(package(payload, option), device)
            resident = torch.cuda.memory_allocated(device) - before
            for path in paths[:3]:
                predict_trial(path, model, encoder, device)
            timing = []
            with measure(device) as memory:
                for path in paths:
                    start = perf_counter()
                    predict_trial(path, model, encoder, device)
                    torch.cuda.synchronize(device)
                    timing.append((perf_counter() - start) * 1000)
            rows.append(dict(category=category, variant=variant, resident_bytes=resident,
                             bank_bytes=len(package(payload, option)), p50_ms=float(np.median(timing)),
                             images=len(paths), **memory))
            del model
        print(f'{category}: profiled four exact execution modes', flush=True)
    save_json(args.output / 'profile.json', dict(gpu=torch.cuda.get_device_name(device), rows=rows))
    return rows


def rank(rows):
    grouped = {name: [row for row in rows if row['variant'] == name] for name in OPTIONS}
    return sorted(OPTIONS, key=lambda name: (
        np.median([r['vram_peak_bytes'] for r in grouped[name]]),
        np.median([r['p50_ms'] for r in grouped[name]])))


def verify(args, device, encoder, chosen):
    results = []
    for category in CATEGORIES:
        paths, _, fingerprint = test_split(args.cache, args.data, category)
        payload = (args.source / f'{category}.zip').read_bytes()
        new_payload = package(payload, OPTIONS[chosen])
        original = TrialPredictor(payload, device)
        optimized = TrialPredictor(new_payload, device)
        wrn, dino = encoder
        for low, high in ordered_prefetch(paths, views, workers=3):
            layers = encode_tensors(low.unsqueeze(0), wrn, device, True)
            left = compact_wrn_embeddings(layers, original.interpolation_channels)
            right = (left if original.interpolation_channels == optimized.interpolation_channels
                     else compact_wrn_embeddings(layers, optimized.interpolation_channels))
            if any(not torch.equal(a, b) for a, b in zip(left, right, strict=True)):
                raise ValueError(f'WRN embeddings differ for {category}')
            for head, features in zip(('mid', 'deep'), encode_dino(high.unsqueeze(0), dino, device), strict=True):
                if not torch.equal(original.raw_head(head, features), optimized.raw_head(head, features)):
                    raise ValueError(f'Cosine scores differ for {category}/{head}')
        before = predict_trial(paths[0], original, encoder, device)
        after = predict_trial(paths[0], optimized, encoder, device)
        if any(not np.array_equal(a, b) for a, b in zip(before, after, strict=True)):
            raise ValueError(f'Final outputs differ for {category}')
        array_save(args.output / 'banks' / f'{category}.zip', new_payload)
        results.append(dict(category=category, fingerprint=fingerprint, images=len(paths),
                            end_to_end_pairs=1, original_bytes=len(payload), optimized_bytes=len(new_payload)))
        print(f'{category}: exact feature and score comparisons on {len(paths)} images', flush=True)
    save_json(args.output / 'verification.json', dict(variant=chosen, execution=OPTIONS[chosen], classes=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        device = start_device()
        encoder = encoders(METHOD, device, ARCHIVE, low_memory=True)
        profile_path = args.output / 'profile.json'
        rows = json.loads(profile_path.read_text())['rows'] if profile_path.is_file() else profile(args, device, encoder)
        ranked = rank(rows)
        print('Execution modes ranked by measured peak VRAM:', ', '.join(ranked), flush=True)
        verify(args, device, encoder, ranked[0])


if __name__ == '__main__':
    main()
