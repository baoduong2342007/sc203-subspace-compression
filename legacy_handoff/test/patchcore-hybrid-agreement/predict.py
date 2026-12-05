"""Run the packaged Hybrid Agreement model on an image."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
for folder in ('src', 'src/core', 'src/comparison', 'src/advanced'):
    sys.path.insert(0, str(ROOT / folder))

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from advanced import Predictor, encoders, predict_compact, predict_path
from experiment import start_device
from raw_scores import full_frame_views, views


def bank_payload(category, compact):
    manifest_file = 'compact-manifest.json' if compact else 'manifest.json'
    bank_folder = 'banks-compact' if compact else 'banks'
    manifest = json.loads((ROOT / 'models' / manifest_file).read_text(encoding='utf-8'))
    bank = ROOT / 'models' / bank_folder / f'{category}.zip'
    info = manifest['files'].get(bank.relative_to(ROOT).as_posix())
    if info is None:
        raise ValueError('Unknown category. Choose a bank name from models/banks.')
    payload = bank.read_bytes()
    if len(payload) != info['bytes'] or hashlib.sha256(payload).hexdigest() != info['sha256']:
        raise ValueError(f'Bank checksum differs from models/{manifest_file}')
    return manifest['method'], payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category', required=True)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Output heatmap .npy file')
    parser.add_argument('--compact', action='store_true', help='Use compact banks and lower-memory inference')
    parser.add_argument('--encoder-dir', type=Path,
                        help='FP16 or losslessly compressed encoder package')
    parser.add_argument('--bank-file', type=Path, help='Use a locally generated compact bank archive')
    args = parser.parse_args()
    config = json.loads((ROOT / 'config.json').read_text())
    try:
        if args.bank_file is None:
            method, payload = bank_payload(args.category, args.compact)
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
    if args.bank_file is None and config['method'] != method:
        raise ValueError('Config and checkpoint method differ')
    with torch.inference_mode():
        device = start_device()
        compact = args.compact or args.bank_file is not None
        preprocess = full_frame_views if metadata.get('preprocessing') == 'full-frame' else views
        directory = args.encoder_dir
        if method in ('multiscale-subspace-s14', 'multiscale-subspace-b14', 'multiscale-subspace-b14-b16',
                      'multiscale-subspace-v2-s14', 'multiscale-subspace-v2-b14', 'multiscale-subspace-v2-dual'):
            from multiscale_subspace import predict_file

            if metadata.get('category') != args.category:
                parser.error('--category must match the category stored in this bank')
            score, maps = predict_file(args.image, payload, metadata, directory or ROOT / 'models/encoders-subspace', device)
        else:
            if directory is None:
                compressed = ROOT / 'models/encoders-lossless'
                directory = compressed if compact and (compressed / 'encoders.json').is_file() else ROOT / 'models/encoders'
            encoder = encoders(method, device, directory, low_memory=compact)
            with ZipFile(BytesIO(payload)) as archive:
                trial = 'trial.json' in archive.namelist()
            if metadata.get('localization') == 'registered-context-v1':
                from registered_context import RegisteredPredictor

                score, maps = RegisteredPredictor(payload, device).predict_image(args.image, encoder, device)
            elif trial:
                from search_50 import TrialPredictor, predict_trial

                score, maps = predict_trial(args.image, TrialPredictor(payload, device), encoder, device,
                                            preprocess=preprocess)
            else:
                model = Predictor(payload, method, device)
                infer = predict_compact if compact and len(model.heads) == 4 else predict_path
                score, maps = infer(args.image, model, *encoder, device, preprocess=preprocess)
    heatmap = maps[0]
    if heatmap.shape != (224, 224) or not np.isfinite(heatmap).all() or not np.isfinite(score).all():
        raise ValueError('Nonfinite prediction or unexpected heatmap shape')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, heatmap)
    print(json.dumps(dict(category=args.category, score=float(score[0]),
                          shape=list(heatmap.shape), heatmap=str(args.output))))


if __name__ == '__main__':
    main()
