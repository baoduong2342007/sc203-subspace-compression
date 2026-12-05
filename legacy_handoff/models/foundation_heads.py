"""Build PCA residual and spatial retrieval heads on frozen DINOv2."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from predict import encoders, start_device

import numpy as np
import torch
from torch.nn import functional as F

from advanced import encode_dino, views
from benchmark import measure
from benchmark_compact import ARCHIVE, test_split
from benchmark_ensemble import splits
from experiment import array_save
from fast_inference import ordered_prefetch
from raw_scores import batches
from summarize import CATEGORIES

GRID = 28
RANK = 48


def input_image(path):
    return views(path, need_wrn=False)[1]


def fit(paths, encoder, device, *, load_image=input_image):
    rng = np.random.default_rng(0)
    sample = [paths[index] for index in sorted(rng.choice(len(paths), min(48, len(paths)), replace=False))]
    sums = None
    rows = []

    def prepare(block):
        return torch.stack([load_image(path) for path in block])

    for inputs in ordered_prefetch(batches(sample, 4), prepare, workers=3):
        mid, deep = encode_dino(inputs, encoder, device)
        n = len(inputs)
        rows.append(mid.reshape(n, GRID * GRID, -1)[:, ::4].flatten(0, 1))
        positions = deep.reshape(n, GRID, GRID, -1).sum(0).permute(2, 0, 1).unsqueeze(0)
        sums = positions if sums is None else sums + positions
    pool = torch.cat(rows)
    center = pool.mean(0)
    centered = pool - center
    _, vectors = torch.linalg.eigh(centered.T @ centered)
    basis = vectors[:, -RANK:].contiguous()
    positions = F.avg_pool2d(sums, 2, 2)[0].permute(1, 2, 0).flatten(0, 1)
    return dict(center=center.cpu().numpy().astype(np.float16),
                basis=basis.cpu().numpy().astype(np.float16),
                positions=F.normalize(positions, dim=1).cpu().numpy().astype(np.float16))


class FoundationHeads:
    def __init__(self, fields, device, active=('subspace', 'spatial')):
        self.active = active
        if 'subspace' in active:
            self.center = torch.as_tensor(fields['center'], device=device).float()
            self.basis = torch.as_tensor(fields['basis'], device=device).float()
        if 'spatial' in active:
            bank = F.normalize(torch.as_tensor(fields['positions'], device=device).float(), dim=1)
            self.positions = bank
            # One local neighborhood around each query cell, clipped at the image boundary.
            axis = torch.arange(GRID, device=device) // 2
            yy, xx = torch.meshgrid(axis, axis, indexing='ij')
            offsets = torch.arange(-1, 2, device=device)
            dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
            n = GRID // 2
            y = (yy.flatten()[:, None] + dy.flatten()).clamp(0, n - 1)
            x = (xx.flatten()[:, None] + dx.flatten()).clamp(0, n - 1)
            self.indices = y * n + x

    def scores(self, mid, deep):
        result = {}
        if 'subspace' in self.active:
            residual = mid - self.center
            norm = residual.square().sum(1) - (residual @ self.basis).square().sum(1)
            result['subspace'] = norm.clamp_min_(0.).sqrt_().reshape(-1, GRID * GRID)
        if 'spatial' in self.active:
            # Gather the local scores from a small 196-column similarity matrix.
            similarities = (deep @ self.positions.T).reshape(-1, GRID * GRID, len(self.positions))
            local = similarities.gather(2, self.indices.unsqueeze(0).expand(len(similarities), -1, -1))
            result['spatial'] = (1 - local.amax(2)).clamp_min_(0.)
        return result


def npz_bytes(fields):
    handle = BytesIO()
    np.savez_compressed(handle, **fields)
    return handle.getvalue()


def run(args, device):
    _, encoder = encoders('dino-two', device, ARCHIVE, low_memory=True)
    for category in CATEGORIES:
        raw_path = args.output / 'foundation-raw' / f'{category}.npz'
        bank_path = args.output / 'foundation-banks' / f'{category}.npz'
        test, ids, fingerprint = test_split(args.cache, args.data, category)
        if raw_path.is_file() and bank_path.is_file():
            with np.load(raw_path, allow_pickle=False) as stored:
                if json.loads(stored['meta'].item())['fingerprint'] == fingerprint:
                    continue
        split = splits(args.cache, args.data, category)
        with measure(device) as memory:
            fields = fit(split['build'], encoder, device)
        scorer = FoundationHeads(fields, device)
        raw = {'meta': json.dumps(dict(fingerprint=fingerprint, ids=ids, fit=memory))}
        for name, paths in (('normal', split['calibration']), ('test', test)):
            parts = {'subspace': [], 'spatial': []}
            for image in ordered_prefetch(paths, input_image, workers=3):
                scores = scorer.scores(*encode_dino(image.unsqueeze(0), encoder, device))
                for head, rows in scores.items():
                    parts[head].append(rows)
            raw.update({f'{name}_{head}': torch.cat(parts[head]).cpu().numpy() for head in parts})
        array_save(bank_path, npz_bytes(fields))
        array_save(raw_path, npz_bytes(raw))
        print(f'{category}: PCA and spatial retrieval, {len(test)} test images', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    with torch.inference_mode():
        run(options, start_device())
