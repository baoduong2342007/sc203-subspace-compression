"""Fair-resolution ablations (VisA + MVTec) and 512x512 high-res VisA mask audit."""
from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from predict import ROOT
from fast_inference import ordered_prefetch
from multiscale_subspace import (ARCH_SPECS, BLOCKS, SIZES, Detector, Head, calibration,
                                 features, features_with_prefix, fit_global_head, fit_head,
                                 global_descriptor, load_encoder, prepare_encoder, views)
from raw_scores import batches

SAVED_PATH = sys.path.copy()
BENCH_DIR = ROOT.parent / 'sota-competitors-benchmark'
sys.path.append(str(BENCH_DIR))
from common import (CATEGORIES, VISA_CATEGORIES, VISA_DIR, evaluate_predictions,
                    load_mvtec_split, load_visa_split, save_json, setup_anomalib_paths, start_device)
from patchcore_budget.datasets import load_manifest, resolve_dataset_path
setup_anomalib_paths()
from anomalib.models.image.dinomaly.torch_model import DinomalyModel
from metrics_ext import ExtendedLocalization, binary_auroc_and_ap
from run_training_free_sota import fit_subspacead_pca, gaussian_blur_cv2_style, mtop1p_score
sys.path[:] = SAVED_PATH

ENCODERS = ROOT / 'models/encoders-subspace'
OUT_DIR = ROOT / 'outputs/multiscale-ablations'
SUB_LAYERS = (5, 6, 7, 8)
ALL_BLOCKS = (5, 6, 7, 8, 9)


def sample(paths, limit, seed=0):
    indices = np.sort(np.random.default_rng(seed).choice(len(paths), min(limit, len(paths)), replace=False))
    return [paths[i] for i in indices]


def image_batches(paths, sizes=SIZES, preprocessing='full-frame', batch_size=4):
    def prepare(group):
        return [torch.stack(images) for images in zip(*(views(p, sizes, preprocessing) for p in group), strict=True)]
    yield from ordered_prefetch(batches(paths, batch_size), prepare, workers=4)


def extract_dual_blocks(paths, encoder, device, sizes, preprocessing, *, need_prefix=True):
    """Extract both ours blocks=(5,7,9) and SubspaceAD blocks=(5,6,7,8) in ONE forward pass."""
    ours_toks = [[] for _ in sizes]
    sub_toks = [[] for _ in sizes]
    descs = []
    idx_ours = [ALL_BLOCKS.index(b) for b in BLOCKS]
    idx_sub = [ALL_BLOCKS.index(b) for b in SUB_LAYERS]
    for batch in image_batches(paths, sizes, preprocessing, batch_size=4):
        for s_i, ims in enumerate(batch):
            x = ims.to(device, dtype=torch.float16)
            if s_i == 0 and need_prefix:
                levels = encoder.forward_intermediates(
                    x, indices=list(ALL_BLOCKS), norm=False, stop_early=True,
                    output_fmt='NLC', intermediates_only=True, return_prefix_tokens=True,
                )
                pts = [t[0].float() for t in levels]
                pref = sum(F.layer_norm(levels[j][1].float(), (levels[j][1].shape[-1],)).mean(1) for j in idx_ours) / len(idx_ours)
                tok_ours = sum(pts[j] for j in idx_ours) / len(idx_ours)
                tok_sub = sum(pts[j] for j in idx_sub) / len(idx_sub)
                descs.append(global_descriptor(pref, tok_ours).half().cpu())
            else:
                pts = encoder.forward_intermediates(
                    x, indices=list(ALL_BLOCKS), norm=False, stop_early=True,
                    output_fmt='NLC', intermediates_only=True,
                )
                tok_ours = sum(pts[j].float() for j in idx_ours) / len(idx_ours)
                tok_sub = sum(pts[j].float() for j in idx_sub) / len(idx_sub)
            ours_toks[s_i].append(tok_ours.half().cpu())
            sub_toks[s_i].append(tok_sub.half().cpu())
    return (
        [torch.cat(x) for x in ours_toks],
        [torch.cat(x) for x in sub_toks],
        torch.cat(descs) if need_prefix else None,
    )


def score_subspacead_map(tokens, mu, comp, out_size, device):
    n_imgs, n_patches, dim = tokens.shape
    side = int(round(n_patches ** 0.5))
    maps = []
    for chunk in tokens.split(32):
        x = chunk.to(device=device, dtype=torch.float32).reshape(-1, dim)
        recon = ((x - mu) @ comp) @ comp.T + mu
        err = (x - recon).square().sum(dim=1).reshape(len(chunk), 1, side, side)
        up = F.interpolate(err, size=out_size, mode='bilinear', align_corners=False).squeeze(1)
        maps.append(gaussian_blur_cv2_style(up, k_size=3, sigma=4.0).cpu())
    return torch.cat(maps, dim=0)


def run_ablation_variant(name, labels, evaluator, device, sc_t, hm_t):
    res = evaluator.evaluate_device(hm_t.to(device=device, dtype=torch.float32))
    ia, ip = binary_auroc_and_ap(labels, sc_t.detach().cpu().numpy())
    return dict(
        variant=name,
        image_auroc=float(ia),
        image_ap=float(ip),
        **{k: float(v) if isinstance(v, (int, float)) else v for k, v in res.items()},
    )


def build_ours_components(b_toks, b_desc, c_toks, c_desc, t_toks, t_desc, device, *, pooled_only=False, w_ctx=0.18, seed=0):
    rng = np.random.default_rng(seed)
    pools = [[] for _ in b_toks]
    for start in range(0, len(b_toks[0]), 2):
        for i, bt in enumerate(b_toks):
            for row in bt[start:start + 2]:
                pools[i].append(row[rng.choice(len(row), 384, replace=False)])
    pools = [torch.cat(p).to(device) for p in pools]
    spec = ARCH_SPECS['b14']
    fields = [fit_head(p, tail_cap=spec['tail_cap'], context_dims=spec['context_dims'], n_centers=spec['n_centers']) for p in pools]
    heads = [Head(f, device) for f in fields]
    for i, ct in enumerate(c_toks):
        parts = torch.cat([heads[i].components(ct[s:s + 8].to(device).float()) for s in range(0, len(ct), 8)])
        if pooled_only:
            pooled = torch.quantile(parts.transpose(0, 1).flatten(1), parts.new_tensor([0.50, 0.90]), dim=1)
            fields[i]['cal'] = torch.stack([pooled[0], (pooled[1] - pooled[0]).clamp_min(1e-4)])[:, :, None, None].cpu().numpy().astype(np.float16)
        else:
            fields[i]['cal'] = calibration(parts)
    heads = [Head(f, device) for f in fields]

    def get_maps(tok_pair):
        ms = []
        for i, tt in enumerate(tok_pair):
            p_all = torch.cat([heads[i].standardized(tt[s:s + 8].to(device).float()) for s in range(0, len(tt), 8)])
            ms.append((1.0 - w_ctx) * p_all[:, :1] + w_ctx * p_all[:, 1:])
        m224 = [F.interpolate(m, (224, 224), mode='bilinear', align_corners=False)[:, 0] for m in ms]
        if len(m224) == 1:
            return m224[0]
        return 0.4 * m224[0] + 0.6 * m224[1]

    hm_c = get_maps(c_toks)
    hm_t = get_maps(t_toks)
    sc_topk = hm_t.flatten(1).topk(100, dim=1).values.mean(1)
    if b_desc is not None and c_desc is not None and t_desc is not None:
        g_head_dict = fit_global_head(b_desc.to(device), c_desc.to(device), hm_c.flatten(1).topk(100, dim=1).values.mean(1))
        from multiscale_subspace import GlobalHead
        gh = GlobalHead(g_head_dict, device)
        sc_t = gh.fuse(sc_topk, t_desc.to(device))
    else:
        sc_t = sc_topk
    return sc_t, sc_topk, hm_t


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def run_ablations(encoder, device):
    per_cat_rows = []
    cache_dir = OUT_DIR / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    for ds in ('visa', 'mvtec'):
        cats = VISA_CATEGORIES if ds == 'visa' else CATEGORIES
        pp = 'center-crop' if ds == 'mvtec' else 'full-frame'
        b14_dir = ROOT / ('outputs/multiscale-subspace' if ds == 'visa' else 'outputs/multiscale-subspace-mvtec') / 'seed0'
        s14_dir = ROOT / ('outputs/multiscale-subspace-s14' if ds == 'visa' else 'outputs/multiscale-subspace-s14-mvtec') / 'seed0'

        for cat in cats:
            cache_p = cache_dir / f'{ds}__{cat}.json'
            if cache_p.exists():
                per_cat_rows.extend(json.loads(cache_p.read_text(encoding='utf-8')))
                continue
            print(f'[Ablation] {ds}/{cat}', flush=True)
            data = load_visa_split(cat) if ds == 'visa' else load_mvtec_split(cat)
            evaluator = ExtendedLocalization(data['masks']).on_device(device)
            labels = data['labels']
            cat_rows = []

            # Record locked Step-2 full results directly from seed0 metrics.json
            m_b14 = json.loads((b14_dir / cat / 'metrics.json').read_text())
            m_s14 = json.loads((s14_dir / cat / 'metrics.json').read_text())
            metric_keys = ('small_aupro_05', 'small_aupro_10', 'small_aupro_30',
                           'aupro_05', 'aupro_10', 'aupro_30', 'pixel_auroc', 'pixel_ap',
                           'regions', 'small_regions')
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392+784',
                                 variant='ours_b14_392_784',
                                 image_auroc=m_b14['image_auroc'], image_ap=m_b14['image_ap'],
                                 **{k: m_b14[k] for k in metric_keys}))
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392+784',
                                 variant='ours_b14_topk_score',
                                 image_auroc=m_b14['topk_image_auroc'], image_ap=m_b14['topk_image_ap'],
                                 **{k: m_b14[k] for k in metric_keys}))
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392+784',
                                 variant='ours_s14_392_784',
                                 image_auroc=m_s14['image_auroc'], image_ap=m_s14['image_ap'],
                                 **{k: m_s14[k] for k in metric_keys}))

            build_all = data['splits']['build']['paths']
            build_sub = sample(build_all, 128, 0)
            cal_sub = sample(data['splits']['calibration']['paths'], 64, 0)
            test_all = data['splits']['test']['paths']

            # Extract ALL unique build + cal + test once
            b_all_ours, b_all_sub, b_all_desc = extract_dual_blocks(build_all, encoder, device, SIZES, pp, need_prefix=True)
            idx_b = {p: i for i, p in enumerate(build_all)}
            sel_b = torch.as_tensor([idx_b[p] for p in build_sub], dtype=torch.long)
            b_sub_ours = [x.index_select(0, sel_b) for x in b_all_ours]
            b_sub_desc = b_all_desc.index_select(0, sel_b)

            c_ours, _, c_desc = extract_dual_blocks(cal_sub, encoder, device, SIZES, pp, need_prefix=True)
            t_ours, t_sub, t_desc = extract_dual_blocks(test_all, encoder, device, SIZES, pp, need_prefix=True)

            # 1. SubspaceAD-B14 @ 392 and @ 392+784 (fit on full build_all like reference SubspaceAD)
            mu392, comp392, _ = fit_subspacead_pca(b_all_sub[0], 0.99, None, device)
            map_sub392 = score_subspacead_map(t_sub[0], mu392, comp392, (224, 224), device)
            sc_sub392 = mtop1p_score(map_sub392, 0.01)
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392',
                                 **run_ablation_variant('subspacead_b14_ev99_392', labels, evaluator, device, sc_sub392, map_sub392)))

            mu784, comp784, _ = fit_subspacead_pca(b_all_sub[1], 0.99, None, device)
            map_sub784 = score_subspacead_map(t_sub[1], mu784, comp784, (224, 224), device)
            map_sub_ms = 0.4 * map_sub392.to(device) + 0.6 * map_sub784.to(device)
            sc_sub_ms = mtop1p_score(map_sub_ms, 0.01)
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392+784',
                                 **run_ablation_variant('subspacead_b14_ev99_392_784', labels, evaluator, device, sc_sub_ms, map_sub_ms)))
            del b_all_sub, t_sub, mu392, comp392, mu784, comp784, map_sub392, map_sub784, map_sub_ms

            # 2. Ours @ 392 only (fair single-scale comparison!)
            sc_392, _, hm_392 = build_ours_components(b_sub_ours[:1], b_sub_desc, c_ours[:1], c_desc, t_ours[:1], t_desc, device)
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392',
                                 **run_ablation_variant('ours_b14_392_only', labels, evaluator, device, sc_392, hm_392)))

            # 3. Ours @ 784 only
            sc_784, _, hm_784 = build_ours_components(b_sub_ours[1:2], None, c_ours[1:2], None, t_ours[1:2], None, device)
            cat_rows.append(dict(dataset=ds, category=cat, resolution='784',
                                 **run_ablation_variant('ours_b14_784_only', labels, evaluator, device, sc_784, hm_784)))

            # 4. Ours w/o K-Means context (w_ctx = 0.0)
            sc_nc, _, hm_nc = build_ours_components(b_sub_ours, b_sub_desc, c_ours, c_desc, t_ours, t_desc, device, w_ctx=0.0)
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392+784',
                                 **run_ablation_variant('ours_b14_no_context', labels, evaluator, device, sc_nc, hm_nc)))

            # 5. Ours w/o spatial-pooled calibration (pooled only)
            sc_ns, _, hm_ns = build_ours_components(b_sub_ours, b_sub_desc, c_ours, c_desc, t_ours, t_desc, device, pooled_only=True)
            cat_rows.append(dict(dataset=ds, category=cat, resolution='392+784',
                                 **run_ablation_variant('ours_b14_no_spatial_cal', labels, evaluator, device, sc_ns, hm_ns)))

            save_json(cache_p, cat_rows)
            per_cat_rows.extend(cat_rows)

            del b_all_ours, b_all_desc, b_sub_ours, c_ours, t_ours, evaluator
            torch.cuda.empty_cache()
            gc.collect()

    write_csv(OUT_DIR / 'ablation_per_category.csv', per_cat_rows)
    # Macro summary
    summary = []
    variants_order = [
        ('subspacead_b14_ev99_392', '392'),
        ('subspacead_b14_ev99_392_784', '392+784'),
        ('ours_b14_392_only', '392'),
        ('ours_b14_784_only', '784'),
        ('ours_b14_no_context', '392+784'),
        ('ours_b14_no_spatial_cal', '392+784'),
        ('ours_b14_topk_score', '392+784'),
        ('ours_s14_392_784', '392+784'),
        ('ours_b14_392_784', '392+784'),
    ]
    for ds in ('visa', 'mvtec'):
        for var, res_str in variants_order:
            sub = [r for r in per_cat_rows if r['dataset'] == ds and r['variant'] == var]
            summary.append(dict(
                dataset=ds, variant=var, resolution=res_str, n_categories=len(sub),
                small_aupro_05_pct=100 * np.mean([r['small_aupro_05'] for r in sub]),
                small_aupro_10_pct=100 * np.mean([r['small_aupro_10'] for r in sub]),
                aupro_05_pct=100 * np.mean([r['aupro_05'] for r in sub]),
                aupro_30_pct=100 * np.mean([r['aupro_30'] for r in sub]),
                pixel_ap_pct=100 * np.mean([r['pixel_ap'] for r in sub]),
                image_auroc_pct=100 * np.mean([r['image_auroc'] for r in sub]),
                image_ap_pct=100 * np.mean([r['image_ap'] for r in sub]),
            ))
    write_csv(OUT_DIR / 'ablation_summary.csv', summary)


def run_visa_512_audit(encoder_b14, device):
    """Evaluate VisA at 512x512 ground-truth NEAREST masks (physical multi-pixel small defects)."""
    # Load Dinomaly-B14 once
    dinomaly = DinomalyModel(encoder_name='vit_base_patch14_reg4_dinov2', bottleneck_dropout=0.2, decoder_depth=8)
    ckpt = BENCH_DIR / 'checkpoints/visa__dinomaly-b14-reg4.pt'
    trainable = torch.nn.ModuleList([dinomaly.bottleneck, dinomaly.decoder])
    trainable.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    dinomaly = dinomaly.eval().to(device)

    s14_path = prepare_encoder(ENCODERS, arch='s14')
    s14_digest = hashlib.sha256(s14_path.read_bytes()).hexdigest()
    enc_s14 = load_encoder(s14_path, device, s14_digest, arch='s14')

    rows = []
    for cat in VISA_CATEGORIES:
        print(f'[512px Audit] visa/{cat}', flush=True)
        manifest = load_manifest(VISA_DIR / 'manifests' / f'{cat}.json')
        raw_root = VISA_DIR / 'raw'
        test_recs = [r for r in manifest['records'] if r['split'] == 'test']
        build_paths = [resolve_dataset_path(raw_root, r['path']) for r in manifest['records'] if r['split'] == 'build']
        test_paths = [resolve_dataset_path(raw_root, r['path']) for r in test_recs]
        labels = np.asarray([int(r['label']) for r in test_recs], dtype=np.int64)

        masks_512 = np.zeros((len(test_recs), 512, 512), dtype=bool)
        for idx, rec in enumerate(test_recs):
            if rec['label']:
                mp = resolve_dataset_path(raw_root, rec['mask'])
                with Image.open(mp) as img:
                    masks_512[idx] = np.asarray(img.convert('L').resize((512, 512), Image.Resampling.NEAREST)) > 0

        # Region statistics at 512x512
        areas = []
        for m in masks_512:
            if m.any():
                lbl, cnt = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))
                if cnt > 0:
                    areas.extend(np.bincount(lbl.ravel())[1:].tolist())
        areas_np = np.asarray(areas, dtype=np.int64)
        q25 = float(np.quantile(areas_np, 0.25))
        sm = areas_np[areas_np <= q25]
        stat_info = dict(
            regions_512=int(len(areas_np)),
            small_regions_512=int(len(sm)),
            q25_area_512=q25,
            median_small_area_512=float(np.median(sm)),
            px1_512=int((sm == 1).sum()),
            le4px_512=int((sm <= 4).sum()),
        )

        evaluator = ExtendedLocalization(masks_512).on_device(device)

        # 1. multiscale-subspace-b14 (seed 0) at 512x512
        bank_b14 = (ROOT / f'outputs/multiscale-subspace/seed0/{cat}/bank.zip').read_bytes()
        det_b14 = Detector(bank_b14, device)
        maps_b14, maps_sub = [], []
        sub_b_toks = []
        for batch in image_batches(build_paths, (392,), 'full-frame', batch_size=8):
            pts = encoder_b14.forward_intermediates(batch[0].to(device, dtype=torch.float16), indices=list(SUB_LAYERS),
                                                    norm=False, stop_early=True, output_fmt='NLC', intermediates_only=True)
            sub_b_toks.append((sum(t.float() for t in pts) / len(pts)).cpu())
        mu392, comp392, _ = fit_subspacead_pca(torch.cat(sub_b_toks), 0.99, None, device)
        del sub_b_toks

        for batch in image_batches(test_paths, SIZES, 'full-frame', batch_size=2):
            tok0, pref = features_with_prefix(encoder_b14, batch[0], device, BLOCKS)
            tok1 = features(encoder_b14, batch[1], device, BLOCKS)
            _, hm = det_b14.score_features([tok0, tok1], global_desc=global_descriptor(pref, tok0), out_size=(512, 512))
            maps_b14.append(hm.cpu())
            # Also SubspaceAD-B14 at 392 upsampled to 512x512
            pts = encoder_b14.forward_intermediates(batch[0].to(device, dtype=torch.float16), indices=list(SUB_LAYERS),
                                                    norm=False, stop_early=True, output_fmt='NLC', intermediates_only=True)
            st = (sum(t.float() for t in pts) / len(pts)).reshape(-1, mu392.shape[0])
            recon = ((st - mu392) @ comp392) @ comp392.T + mu392
            err = (st - recon).square().sum(dim=1).reshape(len(batch[0]), 1, 28, 28)
            maps_sub.append(gaussian_blur_cv2_style(F.interpolate(err, (512, 512), mode='bilinear', align_corners=False).squeeze(1)).cpu())

        res_b14 = evaluator.evaluate_device(torch.cat(maps_b14).to(device=device, dtype=torch.float32))
        res_sub = evaluator.evaluate_device(torch.cat(maps_sub).to(device=device, dtype=torch.float32))
        del maps_b14, maps_sub, det_b14, mu392, comp392

        # 2. multiscale-subspace-s14 (seed 0) at 512x512
        bank_s14 = (ROOT / f'outputs/multiscale-subspace-s14/seed0/{cat}/bank.zip').read_bytes()
        det_s14 = Detector(bank_s14, device)
        maps_s14 = []
        for batch in image_batches(test_paths, SIZES, 'full-frame', batch_size=4):
            tok0, pref = features_with_prefix(enc_s14, batch[0], device, BLOCKS)
            tok1 = features(enc_s14, batch[1], device, BLOCKS)
            _, hm = det_s14.score_features([tok0, tok1], global_desc=global_descriptor(pref, tok0), out_size=(512, 512))
            maps_s14.append(hm.cpu())
        res_s14 = evaluator.evaluate_device(torch.cat(maps_s14).to(device=device, dtype=torch.float32))
        del maps_s14, det_s14

        # 3. dinomaly-b14-reg4 at 392 upsampled to 512x512
        maps_dino = []
        for batch in image_batches(test_paths, (392,), 'full-frame', batch_size=4):
            out = dinomaly(batch[0].to(device=device, dtype=torch.float32))
            maps_dino.append(F.interpolate(out.anomaly_map.detach().float(), size=(512, 512), mode='bilinear', align_corners=False).squeeze(1).cpu())
        res_dino = evaluator.evaluate_device(torch.cat(maps_dino).to(device=device, dtype=torch.float32))
        del maps_dino, evaluator, masks_512
        torch.cuda.empty_cache()

        for mdl_name, res in [
            ('multiscale-subspace-s14', res_s14),
            ('multiscale-subspace-b14', res_b14),
            ('subspacead-b14-reg-ev99', res_sub),
            ('dinomaly-b14-reg4', res_dino),
        ]:
            rows.append(dict(
                category=cat, model=mdl_name, **stat_info,
                small_aupro_05_pct=100 * res['small_aupro_05'],
                aupro_05_pct=100 * res['aupro_05'],
                aupro_30_pct=100 * res['aupro_30'],
                pixel_ap_pct=100 * res['pixel_ap'],
            ))

    write_csv(OUT_DIR / 'visa_highres_mask_512.csv', rows)
    del dinomaly, enc_s14


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = start_device()
    b14_path = prepare_encoder(ENCODERS, arch='b14')
    b14_digest = hashlib.sha256(b14_path.read_bytes()).hexdigest()
    encoder_b14 = load_encoder(b14_path, device, b14_digest, arch='b14')
    t0 = perf_counter()
    run_ablations(encoder_b14, device)
    run_visa_512_audit(encoder_b14, device)
    print(f'Completed ablations and 512px audit in {perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
