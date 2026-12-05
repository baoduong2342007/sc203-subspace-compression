"""Prepare the official KolektorSDD2 split and rerun the Hybrid benchmarks."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

SOURCE = 'https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip'
CATEGORY = 'kolektor'


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def prepare(data, archive):
    with archive.open('rb') as stream:
        archive_hash = file_digest(stream, 'sha256').hexdigest()
    normal_train, test, resized_by_coverage = [], [], []
    counts = Counter()
    with ZipFile(archive) as source:
        entries = {}
        for name in source.namelist():
            path = PurePosixPath(name)
            if path.suffix.lower() == '.png' and path.parent.name in ('train', 'test'):
                key = path.parent.name, path.stem.lower()
                if key in entries:
                    raise ValueError(f'Duplicate archive entry for {key}')
                entries[key] = name
        duplicates = [key for key in entries if key[1].endswith(' (copy)')]
        for subset, image_id in duplicates:
            copy = entries.pop((subset, image_id))
            original = entries[subset, image_id.removesuffix(' (copy)')]
            if source.read(copy) != source.read(original):
                raise ValueError(f'Archive copy differs from its original: {copy}')
        for subset, image_id in sorted(entries):
            if image_id.endswith('_gt'):
                continue
            member = entries[subset, image_id]
            payload = source.read(entries[subset, image_id + '_gt'])
            with Image.open(BytesIO(payload)) as mask:
                mask = mask.convert('L').point(lambda value: 255 if value else 0)
            defective = bool(mask.getbbox())
            counts[subset, defective] += 1
            if subset == 'train':
                if not defective:
                    normal_train.append((image_id, member))
                continue
            image_path = f'{CATEGORY}/test/{"bad" if defective else "good"}/{image_id}.png'
            mask_path = f'{CATEGORY}/ground_truth/bad/{image_id}_mask.png' if defective else None
            test.append(dict(image_id=image_path, path=image_path, split='test',
                             label=int(defective), mask=mask_path))
            save_image(data, image_path, source.read(member))
            if defective:
                target = data / mask_path
                target.parent.mkdir(parents=True, exist_ok=True)
                resized = mask.resize((224, 224), Image.Resampling.NEAREST)
                if not resized.getbbox():
                    pixels = np.zeros((224, 224), dtype=np.uint8)
                    ys, xs = np.nonzero(np.asarray(mask))
                    pixels[ys * 224 // mask.height, xs * 224 // mask.width] = 255
                    resized = Image.fromarray(pixels)
                    resized_by_coverage.append(mask_path)
                resized.save(target)
        if counts != {('train', False): 2085, ('train', True): 246,
                      ('test', False): 894, ('test', True): 110}:
            raise ValueError(f'Official split counts differ: {counts}')
        normal_train.sort(key=lambda item: sha256(f'ksdd2-split-0:{item[0]}'.encode()).digest())
        normal_records = []
        for index, (image_id, member) in enumerate(normal_train[:320]):
            path = f'{CATEGORY}/train/good/{image_id}.png'
            save_image(data, path, source.read(member))
            normal_records.append(dict(image_id=path, path=path,
                                       split='build' if index < 256 else 'calibration'))
    document = dict(schema_version=1, dataset='KolektorSDD2', category=CATEGORY, source=SOURCE,
                    archive_sha256=archive_hash, split_seed=0, calibration_fraction=.20,
                    train_good_available=2085, official_train_defective=246,
                    verified_archive_copies=len(duplicates),
                    masks_resized_by_coverage=resized_by_coverage,
                    records=normal_records + test)
    write_json(data / 'manifest.json', document)
    print(f'256 build, 64 calibration, {len(test)} test; archive SHA-256 {archive_hash}', flush=True)


def save_image(data, relative, payload):
    path = data / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def transfer(args):
    import benchmark_magnetic as benchmark
    import torch
    from search_50 import BANKS, POLICIES, trial_id

    old_models = benchmark.ALL_MODELS
    extra_recipes = tuple(name for name in benchmark.RECIPES if name not in benchmark.HISTORIC)
    benchmark.HISTORIC += extra_recipes
    existing_pairs = set(benchmark.TRIALS.values())
    extra_trials = {trial_id(bank, policy): (bank, policy) for bank in BANKS for policy in POLICIES
                    if (bank, policy) not in existing_pairs}
    benchmark.TRIALS.update(extra_trials)
    benchmark.ALL_MODELS = (*old_models, *extra_recipes, *extra_trials)
    paths, records, signature = benchmark.dataset(args.data)
    with torch.inference_mode():
        device = benchmark.start_device()
        if args.phase == 'quality':
            encoder = benchmark.encoders(benchmark.METHOD, device, benchmark.ARCHIVE, low_memory=True)
            benchmark.quality(args, device, encoder, paths, records, signature)
        else:
            benchmark.profile(args, device, paths, signature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'quality', 'profile'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.phase == 'prepare':
        if args.archive is None:
            parser.error('--archive is required for prepare')
        prepare(args.data, args.archive)
    else:
        if args.output is None:
            parser.error('--output is required for quality and profile')
        transfer(args)


if __name__ == '__main__':
    main()
