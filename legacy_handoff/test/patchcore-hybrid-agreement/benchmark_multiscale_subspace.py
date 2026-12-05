"""Build from normal images and evaluate locked multiscale-subspace recipes across seeds and datasets."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from predict import ROOT
import numpy as np
from PIL import Image
import torch

from experiment import array_save
from fast_inference import ordered_prefetch
from multiscale_subspace import (ARCH_SPECS, BLOCKS, EARLY_BLOCKS, V2_BLOCKS, V3_BLOCKS, V3_SIZE, SIZES,
                                 Detector, Head, add_image_calibration, calibration, features,
                                 features_v2_392, features_with_prefix, fit_global_head, fit_global_head_v2,
                                 fit_head, fit_image_calibration, gaussian_blur_separable, global_descriptor,
                                 load_encoder, pack, prepare_encoder, views, views_device)
from raw_scores import batches

project_paths = sys.path.copy()
sys.path.append(str(ROOT.parent / 'sota-competitors-benchmark'))
from common import (BTAD_CATEGORIES, CATEGORIES, VISA_CATEGORIES, evaluate_predictions, load_btad_split,
                    load_kolektor_split, load_mvtec_split, load_visa_split, save_json, start_device)
from metrics_ext import ExtendedLocalization, binary_auroc_and_ap
sys.path[:] = project_paths

ENCODERS = ROOT / 'models/encoders-subspace'


def image_batches(paths, sizes=SIZES, preprocessing='full-frame', batch_size=4):
    def prepare(group):
        return [torch.stack(images) for images in zip(*(views(p, sizes, preprocessing) for p in group), strict=True)]
    yield from ordered_prefetch(batches(paths, batch_size), prepare, workers=4)


def sample(paths, limit, seed):
    indices = np.sort(np.random.default_rng(seed).choice(len(paths), min(limit, len(paths)), replace=False))
    return [paths[i] for i in indices]


def load_magnetic_split():
    data_root = ROOT / 'data/magnetic-tile'
    manifest_path = data_root / 'manifest.json'
    metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    splits = {}
    for split_name in ('build', 'calibration', 'test'):
        recs = [row for row in metadata['records'] if row['split'] == split_name]
        splits[split_name] = {'paths': [data_root / row['path'] for row in recs], 'records': recs}
    test_recs = splits['test']['records']
    masks = np.zeros((len(test_recs), 224, 224), dtype=bool)
    labels = np.asarray([row['label'] for row in test_recs], dtype=np.int64)
    valid = np.ones(len(test_recs), dtype=bool)
    for idx, row in enumerate(test_recs):
        if row['label']:
            with Image.open(data_root / row['mask']) as img:
                masks[idx] = np.asarray(img.convert('L').resize((224, 224), Image.Resampling.NEAREST)) > 0
                if not masks[idx].any():
                    if np.asarray(img.convert('L')).any():
                        raise ValueError(f'Anomaly mask vanished during resize: {row["mask"]}')
                    valid[idx] = False
    return {
        'dataset': 'magnetic_tile',
        'category': 'magnetic_tile',
        'manifest_sha256': manifest_sha,
        'splits': splits,
        'labels': labels,
        'masks': masks,
        'valid_loc_mask': valid,
    }


def extract_cached_split(paths, encoder, extra, device, sizes, preprocessing, *, version='v1'):
    """Extract spatial tokens and global descriptors ONCE across all unique paths."""
    unique_paths = list(dict.fromkeys(paths))
    idx_map = {p: i for i, p in enumerate(unique_paths)}
    toks = [[] for _ in sizes]
    descs, early_descs = [], []
    blocks = V2_BLOCKS if version == 'v2' else BLOCKS
    for batch in image_batches(unique_paths, sizes, preprocessing, batch_size=4):
        if version == 'v2':
            t0, gd, ed = features_v2_392(encoder, batch[0], device)
            early_descs.append(ed.half().cpu())
        else:
            t0, pref = features_with_prefix(encoder, batch[0], device, blocks)
            gd = global_descriptor(pref, t0)
        toks[0].append(t0.half().cpu())
        descs.append(gd.half().cpu())
        toks[1].append(features(encoder, batch[1], device, blocks).half().cpu())
        if extra is not None:
            toks[2].append(features(extra, batch[2], device, V3_BLOCKS).half().cpu())
    return {
        'index': idx_map,
        'tokens': [torch.cat(part) for part in toks],
        'global_desc': torch.cat(descs),
        'early_desc': torch.cat(early_descs) if early_descs else None,
    }


def gather_cached(cache, subset_paths):
    ids = torch.as_tensor([cache['index'][p] for p in subset_paths], dtype=torch.long)
    ed = cache['early_desc'].index_select(0, ids) if cache.get('early_desc') is not None else None
    return [t.index_select(0, ids) for t in cache['tokens']], cache['global_desc'].index_select(0, ids), ed


def fit_from_cache(b_toks, b_desc, b_early, c_toks, c_desc, c_early, spec, device, seed, *, use_global_head=True, version='v1'):
    rng = np.random.default_rng(seed)
    pools = [[] for _ in b_toks]
    for start in range(0, len(b_toks[0]), 2):
        for i, bt in enumerate(b_toks):
            for row in bt[start:start + 2]:
                ids = rng.choice(len(row), 384, replace=False)
                pools[i].append(row[ids])
    pools = [torch.cat(parts).to(device) for parts in pools]
    fields = [
        fit_head(p, tail_cap=spec['tail_cap'], context_dims=spec['context_dims'], n_centers=spec['n_centers'])
        for p in pools
    ]
    fp16_gemm = (version == 'v2')
    alpha = 0.16 if version == 'v2' else 0.25
    heads = [Head(f, device, fp16_gemm=fp16_gemm) for f in fields]
    cal_maps_parts = []
    for i, ct in enumerate(c_toks):
        parts = torch.cat([heads[i].components(ct[s:s + 8].to(device).float()) for s in range(0, len(ct), 8)])
        fields[i]['cal'] = calibration(parts, alpha=alpha)
        if use_global_head:
            cal_head = Head(fields[i], device, fp16_gemm=fp16_gemm)
            cal_std = torch.cat([cal_head.standardized(ct[s:s + 8].to(device).float()) for s in range(0, len(ct), 8)])
            cal_maps_parts.append(.82 * cal_std[:, :1] + .18 * cal_std[:, 1:])
    if not use_global_head:
        return fields, None
    m224 = [F_interp_224(m) for m in cal_maps_parts]
    cal_hm = .4 * m224[0] + .6 * m224[1]
    if version == 'v2':
        cal_hm = 0.75 * cal_hm + 0.25 * gaussian_blur_separable(cal_hm, k_size=3, sigma=2.0)
        g_head = fit_global_head_v2(b_desc.to(device), b_early.to(device), c_desc.to(device), c_early.to(device), cal_hm)
    else:
        cal_map_scores = cal_hm.flatten(1).topk(100, dim=1).values.mean(1)
        g_head = fit_global_head(b_desc.to(device), c_desc.to(device), cal_map_scores)
    return fields, g_head


def F_interp_224(m):
    return torch.nn.functional.interpolate(m, (224, 224), mode='bilinear', align_corners=False)[:, 0]


def read_base(base_output, seed, cat, digest, manifest):
    folder = base_output / f'seed{seed}' / cat
    report = json.loads((folder / 'metrics.json').read_text())
    payload = (folder / 'bank.zip').read_bytes()
    if (report['encoder_sha256'] != digest or report['manifest_sha256'] != manifest
            or hashlib.sha256(payload).hexdigest() != report['bank_sha256'] or report['seed'] != seed):
        raise ValueError('Base bank does not match the encoder, seed or manifest')
    fields = []
    global_head = None
    with ZipFile(BytesIO(payload)) as archive:
        for side in SIZES:
            with np.load(BytesIO(archive.read(f'{side}.npz')), allow_pickle=False) as f:
                fields.append(dict(f))
        if 'global-head.npz' in archive.namelist():
            with np.load(BytesIO(archive.read('global-head.npz')), allow_pickle=False) as gf:
                global_head = dict(gf)
    return fields, global_head, report['fit_seconds']


def fit_v3_head(b_toks_v3, c_toks_v3, device, seed, *, version='v1'):
    rng = np.random.default_rng(seed)
    rows = [row[rng.choice(len(row), 384, replace=False)] for row in b_toks_v3]
    pool = torch.cat(rows).to(device)
    tail_cap = 92 if version == 'v2' else 96
    field = fit_head(pool, tail_cap=tail_cap, context_dims=48, n_centers=320)
    head = Head(field, device, fp16_gemm=(version == 'v2'))
    parts = torch.cat([head.components(c_toks_v3[s:s + 8].to(device).float()) for s in range(0, len(c_toks_v3), 8)])
    field['cal'] = calibration(parts, alpha=0.16 if version == 'v2' else 0.25)
    return field


def profile(dst, paths, encoder, extra, sizes, preprocessing, device):
    model = Detector((dst / 'bank.zip').read_bytes(), device)
    selected = [paths[i] for i in np.linspace(0, len(paths) - 1, min(40, len(paths)), dtype=int)]

    def predict_one(path):
        batch = [view[None] for view in views_device(path, sizes, preprocessing, device)]
        score, heatmap = model.predict(batch, encoder, device, extra)
        return score.cpu(), heatmap.cpu()

    for path in selected[:5]:
        predict_one(path)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for path in selected:
        start = perf_counter()
        score, heatmap = predict_one(path)
        torch.cuda.synchronize(device)
        elapsed.append(1000 * (perf_counter() - start))
        if not torch.isfinite(score).all() or not torch.isfinite(heatmap).all():
            raise ValueError('Nonfinite single-image prediction')
    result = dict(batch_size=1, images=len(elapsed), warmup=5, gpu=torch.cuda.get_device_name(device),
                  p50_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    pair = [torch.stack(v) for v in zip(*(views_device(p, sizes, preprocessing, device) for p in selected[:2]), strict=True)]
    grouped_score, grouped_map = model.predict(pair, encoder, device, extra)
    single_score, single_map = predict_one(selected[0])
    result['first_score_batch1_vs2_abs_diff'] = (single_score - grouped_score[:1].cpu()).abs().max().item()
    result['first_map_batch1_vs2_max_abs_diff'] = (single_map - grouped_map[:1].cpu()).abs().max().item()
    save_json(dst / 'profile.json', result)
    print(json.dumps(result), flush=True)


def extract_tokens(batch, encoder, extra, device, *, version='v1'):
    if version == 'v2':
        t0, gdesc, edesc = features_v2_392(encoder, batch[0], device)
        tokens = [t0, features(encoder, batch[1], device, V2_BLOCKS)]
    else:
        t0, pref = features_with_prefix(encoder, batch[0], device)
        tokens = [t0, features(encoder, batch[1], device)]
        gdesc, edesc = global_descriptor(pref, t0), None
    if extra is not None:
        tokens.append(features(extra, batch[2], device, V3_BLOCKS))
    return tokens, gdesc, edesc


def output_folder_for(dataset: str, arch: str, with_dinov3: bool, calibrate_image: bool, *, version: str = 'v1') -> Path:
    prefix = 'multiscale-subspace-v2' if version == 'v2' else 'multiscale-subspace'
    if arch == 's14':
        suffix = '' if dataset == 'visa' else f'-{dataset}'
        out = ROOT / f'outputs/{prefix}-s14{suffix}'
    else:
        suffix = '' if dataset == 'visa' else f'-{dataset}'
        out = ROOT / f'outputs/{prefix}{suffix}'
    if with_dinov3:
        out = out.with_name(out.name + '-dual')
    if calibrate_image:
        out = out.with_name(out.name + '-image')
    return out


def dataset_categories(dataset: str):
    if dataset == 'visa':
        return VISA_CATEGORIES
    if dataset == 'mvtec':
        return CATEGORIES
    if dataset == 'btad':
        return BTAD_CATEGORIES
    if dataset == 'kolektor':
        return ('kolektor',)
    if dataset == 'magnetic':
        return ('magnetic_tile',)
    raise ValueError(dataset)


def load_any_split(dataset: str, cat: str):
    if dataset == 'visa':
        return load_visa_split(cat)
    if dataset == 'mvtec':
        return load_mvtec_split(cat)
    if dataset == 'btad':
        return load_btad_split(cat)
    if dataset == 'kolektor':
        return load_kolektor_split()
    if dataset == 'magnetic':
        return load_magnetic_split()
    raise ValueError(dataset)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('categories', nargs='*', metavar='CATEGORY')
    parser.add_argument('--seed', type=int, nargs='+', default=[0])
    parser.add_argument('--arch', choices=('s14', 'b14'), default='b14')
    parser.add_argument('--version', choices=('v1', 'v2'), default='v2')
    parser.add_argument('--with-dinov3', action='store_true', help='Extend existing banks of the same seeds')
    parser.add_argument('--dataset', choices=('visa', 'mvtec', 'kolektor', 'magnetic', 'btad'), default='visa')
    parser.add_argument('--profile', action='store_true', help='Time existing banks at batch one')
    parser.add_argument('--calibrate-image', action='store_true', help='Fit a normal-only image-score calibration')
    parser.add_argument('--no-global-head', action='store_true', help='Omit GlobalHead and use pure topk(100) image score')
    args = parser.parse_args()
    if args.with_dinov3 and args.arch != 'b14':
        parser.error('--with-dinov3 requires --arch b14')
    categories = dataset_categories(args.dataset)
    if set(args.categories) - set(categories) or len(set(args.seed)) != len(args.seed):
        parser.error('Use categories belonging to the dataset and distinct seeds')
    torch.set_num_threads(2)
    device = start_device()
    spec = ARCH_SPECS[args.arch]
    path = prepare_encoder(ENCODERS, arch=args.arch)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    encoder = load_encoder(path, device, digest, arch=args.arch)
    base_output = output_folder_for(args.dataset, args.arch, False, False, version=args.version)
    preprocessing = 'center-crop' if args.dataset == 'mvtec' else 'full-frame'
    out = output_folder_for(args.dataset, args.arch, args.with_dinov3, args.calibrate_image, version=args.version)
    sizes = (*SIZES, V3_SIZE) if args.with_dinov3 else SIZES
    encoder_bytes = path.stat().st_size
    extra_digest = None
    extra = None
    if args.with_dinov3:
        extra_path = prepare_encoder(ENCODERS, v3=True)
        extra_digest = hashlib.sha256(extra_path.read_bytes()).hexdigest()
        extra = load_encoder(extra_path, device, extra_digest, v3=True)
        encoder_bytes += extra_path.stat().st_size
    uncalibrated = output_folder_for(args.dataset, args.arch, args.with_dinov3, False, version=args.version)

    for cat in args.categories or categories:
        if not args.profile and all((out / f'seed{s}' / cat / 'metrics.json').exists() and (out / f'seed{s}' / cat / 'bank.zip').exists() for s in args.seed):
            continue
        data = load_any_split(args.dataset, cat)
        if args.profile:
            for seed in args.seed:
                profile(out / f'seed{seed}' / cat, data['splits']['test']['paths'],
                        encoder, extra, sizes, preprocessing, device)
            continue

        print(f'{args.dataset}/{cat} ({args.version}-{args.arch}{"-dual" if args.with_dinov3 else ""}): extracting features for seeds {args.seed}', flush=True)
        build_paths = data['splits']['build']['paths']
        cal_paths = data['splits']['calibration']['paths']
        test_paths = data['splits']['test']['paths']

        union_build = [p for s in args.seed for p in sample(build_paths, 128, s)]
        union_cal = [p for s in args.seed for p in sample(cal_paths, 64, s)]
        b_cache = extract_cached_split(union_build, encoder, extra, device, sizes, preprocessing, version=args.version) if not args.calibrate_image else None
        c_cache = extract_cached_split(union_cal, encoder, extra, device, sizes, preprocessing, version=args.version)

        models, results = {}, {}
        for seed in args.seed:
            dst = out / f'seed{seed}' / cat
            begin = perf_counter()
            base_seconds = 0.0
            source = uncalibrated / f'seed{seed}' / cat
            if args.calibrate_image and (source / 'metrics.json').exists():
                prior = json.loads((source / 'metrics.json').read_text())
                payload = (source / 'bank.zip').read_bytes()
                if (prior['manifest_sha256'] != data['manifest_sha256'] or prior['encoder_sha256'] != digest
                        or prior.get('v3_sha256') != extra_digest or prior['bank_sha256'] != hashlib.sha256(payload).hexdigest()):
                    raise ValueError('Incompatible source bank for image calibration')
                base_seconds = prior['fit_seconds']
            elif args.with_dinov3:
                fields, g_head, base_seconds = read_base(base_output, seed, cat, digest, data['manifest_sha256'])
                bt, _, _ = gather_cached(b_cache, sample(build_paths, 128, seed))
                ct, _, _ = gather_cached(c_cache, sample(cal_paths, 64, seed))
                fields.append(fit_v3_head(bt[2], ct[2], device, seed, version=args.version))
                payload = pack(fields, cat, digest, extra_digest, preprocessing, arch=args.arch, global_head=g_head, version=args.version)
            else:
                bt, bd, be = gather_cached(b_cache, sample(build_paths, 128, seed))
                ct, cd, ce = gather_cached(c_cache, sample(cal_paths, 64, seed))
                fields, g_head = fit_from_cache(bt, bd, be, ct, cd, ce, spec, device, seed, use_global_head=not args.no_global_head, version=args.version)
                payload = pack(fields, cat, digest, preprocessing=preprocessing, arch=args.arch, global_head=g_head, version=args.version)
            if args.calibrate_image:
                original = Detector(payload, device)
                ct, _, _ = gather_cached(c_cache, sample(cal_paths, 128 if len(cal_paths) >= 128 else 64, seed))
                sig = [original.outputs([t[s:s + 8].to(device).float() for t in ct], signature_only=True)
                       for s in range(0, len(ct[0]), 8)]
                payload = add_image_calibration(payload, fit_image_calibration(torch.cat(sig)))
                del original
            array_save(dst / 'bank.zip', payload)
            models[seed] = Detector((dst / 'bank.zip').read_bytes(), device)
            results[seed] = dict(dataset=args.dataset, version=args.version, arch=args.arch, category=cat, seed=seed,
                                 manifest_sha256=data['manifest_sha256'],
                                 bank_bytes=len(payload), bank_sha256=hashlib.sha256(payload).hexdigest(),
                                 encoder_sha256=digest, v3_sha256=extra_digest, encoder_bytes=encoder_bytes,
                                 fit_seconds=base_seconds + perf_counter() - begin)

        del b_cache, c_cache
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        scores = {s: [] for s in args.seed}
        topk_scores = {s: [] for s in args.seed}
        maps = {s: [] for s in args.seed}
        begin = perf_counter()
        for batch in image_batches(test_paths, sizes, preprocessing, batch_size=2):
            tokens, gdesc, edesc = extract_tokens(batch, encoder, extra, device, version=args.version)
            for seed, model in models.items():
                score, heatmap = model.score_features(tokens, global_desc=gdesc, early_desc=edesc)
                scores[seed].append(score.cpu())
                topk_scores[seed].append(heatmap.flatten(1).topk(100, dim=1).values.mean(1).cpu())
                maps[seed].append(heatmap.cpu())
            del tokens, gdesc, edesc
        elapsed = perf_counter() - begin
        peak = torch.cuda.max_memory_allocated(device)

        valid_loc = data.get('valid_loc_mask')
        eval_masks = data['masks'][valid_loc] if valid_loc is not None else data['masks']
        evaluator = ExtendedLocalization(eval_masks).on_device(device)
        for seed in args.seed:
            sc_all = torch.cat(scores.pop(seed))
            tk_all = torch.cat(topk_scores.pop(seed))
            mp_all = torch.cat(maps.pop(seed))
            topk_auroc, topk_ap = binary_auroc_and_ap(data['labels'], tk_all.numpy())
            if valid_loc is not None:
                img_auroc, img_ap = binary_auroc_and_ap(data['labels'], sc_all.numpy())
                loc_res = evaluator.evaluate_device(mp_all[torch.as_tensor(valid_loc)].to(device=device, dtype=torch.float32))
                metrics = dict(image_auroc=float(img_auroc), image_ap=float(img_ap), **loc_res, localization_images=int(valid_loc.sum()))
            else:
                metrics = evaluate_predictions(data['labels'], data['masks'], sc_all, mp_all, device, evaluator=evaluator)
            metrics['topk_image_auroc'] = float(topk_auroc)
            metrics['topk_image_ap'] = float(topk_ap)
            report = dict(**results[seed], test_images=len(test_paths), inference_batch=2,
                          shared_forward_seeds=args.seed, test_seconds=elapsed, peak_inference_allocated_bytes=peak, **metrics)
            save_json(out / f'seed{seed}' / cat / 'metrics.json', report)
            print(f"  {cat} seed {seed}: I-AUROC {100*metrics['image_auroc']:.2f}% (topk {100*topk_auroc:.2f}%), "
                  f"SmallPRO@5 {100*metrics['small_aupro_05']:.2f}%, PRO@30 {100*metrics['aupro_30']:.2f}%, "
                  f"{report['bank_bytes']/1024:.1f} KiB", flush=True)
        del models, maps, scores, topk_scores, evaluator
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
