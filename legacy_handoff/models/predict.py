"""Run a packaged sub-megabyte Hybrid PatchCore model on an image."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
for folder in ('src', 'src/models', 'src/core', 'src/comparison', 'src/advanced'):
    sys.path.insert(0, str(ROOT / folder))

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from advanced import Predictor, encoders, predict_compact, predict_path
from experiment import start_device
from raw_scores import full_frame_views, views
from registry import MODEL_SPECS, get_model_spec


CHECKPOINTS = (
    ROOT / 'checkpoints'
    if (ROOT / 'checkpoints' / 'manifest.json').exists() or not (ROOT / 'models').exists()
    else ROOT / 'models'
)


def bank_payload(category, compact, checkpoints_dir=CHECKPOINTS):
    manifest_file = 'compact-manifest.json' if compact else 'manifest.json'
    bank_folder = 'banks-compact' if compact else 'banks'
    manifest_path = checkpoints_dir / manifest_file
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    bank = checkpoints_dir / bank_folder / f'{category}.zip'
    info = manifest['files'].get(f'models/{bank_folder}/{category}.zip') or manifest['files'].get(
        bank.relative_to(ROOT).as_posix()
    )
    if info is None:
        raise ValueError(f'Unknown category "{category}". Choose a bank name from {checkpoints_dir / bank_folder}.')
    payload = bank.read_bytes()
    if len(payload) != info['bytes'] or hashlib.sha256(payload).hexdigest() != info['sha256']:
        raise ValueError(f'Bank checksum differs from {manifest_path}')
    return manifest['method'], payload


def format_model_catalog():
    rows = []
    for spec in MODEL_SPECS.values():
        rows.append(
            dict(
                name=spec.name,
                display_name=spec.display_name,
                recipe=spec.recipe,
                banks=list(spec.banks),
                bank_size_kib_mvtec=spec.bank_size_kib_mvtec,
                peak_vram_mib_mvtec=spec.peak_vram_mib_mvtec,
                description=spec.description,
            )
        )
    return json.dumps(rows, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-models', action='store_true', help='Print standardized model specifications and exit')
    parser.add_argument(
        '--model',
        default='hybrid-agreement-compact',
        choices=tuple(MODEL_SPECS),
        help='Standardized model family name (default: hybrid-agreement-compact)',
    )
    parser.add_argument('--category', help='Dataset category name (required unless --list-models is set)')
    parser.add_argument('--image', type=Path, help='Input image path (required unless --list-models is set)')
    parser.add_argument('--output', type=Path, help='Output heatmap .npy file (required unless --list-models is set)')
    parser.add_argument('--compact', action='store_true', help='Use compact banks and lower-memory inference')
    parser.add_argument('--bank-file', type=Path, help='Use a locally generated compact bank archive')
    parser.add_argument(
        '--checkpoints-dir',
        type=Path,
        default=CHECKPOINTS,
        help='Directory containing manifest JSON files and bank archives',
    )
    parser.add_argument(
        '--encoders-dir',
        type=Path,
        default=CHECKPOINTS / 'encoders',
        help='Directory containing exported FP16 safetensors encoders (falls back to Torchvision/timm if absent)',
    )
    args = parser.parse_args()

    if args.list_models:
        print(format_model_catalog())
        return

    missing = [flag for flag, val in (('--category', args.category), ('--image', args.image), ('--output', args.output)) if val is None]
    if missing:
        parser.error(f'The following arguments are required for inference: {", ".join(missing)}')

    spec = get_model_spec(args.model)
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    try:
        if args.bank_file is None:
            method, payload = bank_payload(args.category, args.compact, checkpoints_dir=args.checkpoints_dir)
            metadata = {}
        else:
            payload = args.bank_file.read_bytes()
            with ZipFile(BytesIO(payload)) as archive:
                metadata = json.loads(archive.read('recipe.json'))
            method = metadata['method']
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if not args.image.is_file():
        parser.error(f'Image does not exist: {args.image}')
    if args.output.suffix != '.npy':
        parser.error('--output must end in .npy')
    if not torch.cuda.is_available():
        parser.error('This deployment uses FP16 encoders and requires CUDA.')
    if args.bank_file is None and args.model == 'hybrid-agreement-compact' and config['method'] != method:
        raise ValueError('Config and checkpoint method differ')

    with torch.inference_mode():
        device = start_device()
        compact = args.compact or args.bank_file is not None or spec.name != 'hybrid-mid'
        preprocess = full_frame_views if metadata.get('preprocessing') == 'full-frame' else views
        encoder = encoders(method, device, args.encoders_dir, low_memory=compact)
        with ZipFile(BytesIO(payload)) as archive:
            trial = 'trial.json' in archive.namelist()
        if trial:
            from search_50 import TrialPredictor, predict_trial

            score, maps = predict_trial(
                args.image, TrialPredictor(payload, device), encoder, device, preprocess=preprocess
            )
        else:
            model = Predictor(payload, method, device)
            infer = predict_compact if compact and len(model.heads) == 4 else predict_path
            score, maps = infer(args.image, model, *encoder, device, preprocess=preprocess)
    heatmap = maps[0]
    if heatmap.shape != (224, 224) or not np.isfinite(heatmap).all() or not np.isfinite(score).all():
        raise ValueError('Nonfinite prediction or unexpected heatmap shape')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, heatmap)
    print(
        json.dumps(
            dict(
                model=spec.name,
                category=args.category,
                score=float(score[0]),
                shape=list(heatmap.shape),
                heatmap=str(args.output),
            )
        )
    )


if __name__ == '__main__':
    main()
