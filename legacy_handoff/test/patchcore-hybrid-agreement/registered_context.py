"""Localize board defects against a registered, normal-only color reference."""
from dataclasses import replace
from io import BytesIO
import json
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from advanced import Predictor, RECIPES, encode_dino, encode_tensors
from deployment import features_from_layers
from optimize_banks import write_member
from raw_scores import full_frame_views
from search_50 import METHOD, fuse

SIDE = 384
SIZE = (SIDE, SIDE)


def color_view(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize(SIZE, Image.Resampling.BILINEAR))


def gray(rgb, size):
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (size, size),
                      interpolation=cv2.INTER_AREA).astype(np.float32) / 255.


def register(ref_gray, rgb):
    """Estimate a template-to-image affine warp, allowing a reversed board."""
    candidates = []
    criterion = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
    for reverse in (False, True):
        view = cv2.flip(rgb, -1) if reverse else rgb
        small = gray(view, 96)
        offset, _ = cv2.phaseCorrelate(ref_gray[0], small)
        warp = np.eye(2, 3, dtype=np.float32)
        warp[:, 2] = np.clip(offset, -24, 24)
        try:
            corr, warp = cv2.findTransformECC(ref_gray[0], small, warp, cv2.MOTION_AFFINE, criterion)
        except cv2.error:
            continue
        stretch = np.linalg.svd(warp[:, :2], compute_uv=False)
        if .72 < min(stretch) and max(stretch) < 1.35 and np.linalg.det(warp[:, :2]) > 0:
            candidates.append((corr, reverse, warp))
    if not candidates:
        return None
    corr, reverse, warp = max(candidates, key=lambda item: item[0])
    if corr < .45:
        return None
    view = cv2.flip(rgb, -1) if reverse else rgb
    warp[:, 2] *= 2
    try:
        _, refined = cv2.findTransformECC(ref_gray[1], gray(view, 192), warp.copy(),
                                         cv2.MOTION_AFFINE, criterion)
        if np.max(np.abs(refined - warp)) < 5:
            warp = refined
    except cv2.error:
        pass
    warp[:, 2] *= 2
    aligned = cv2.warpAffine(view, warp, SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    return aligned, warp, reverse


def blurred(rgb):
    return cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 1.0)


def residual(aligned, template):
    x = blurred(aligned)
    offset = np.median((x - template)[::8, ::8], axis=(0, 1))
    x -= offset
    # Allow one pixel of local correspondence error at component edges.
    padded = cv2.copyMakeBorder(template, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    best = np.full(SIZE, np.inf, dtype=np.float32)
    for dy, dx in ((1, 1), (0, 1), (2, 1), (1, 0), (1, 2)):
        target = padded[dy:dy + SIDE, dx:dx + SIDE]
        np.minimum(best, np.abs(x - target).mean(axis=2), out=best)
    return cv2.GaussianBlur(best, (0, 0), 1.6)


def fit_registered(payload, split):
    rng = np.random.default_rng(0)
    paths = split['build']['paths']
    sample = [paths[i] for i in rng.choice(len(paths), min(48, len(paths)), replace=False)]
    anchor = color_view(sample[0])
    pyramid = [gray(anchor, s) for s in (96, 192)]
    aligned = [anchor]
    for path in sample[1:]:
        match = register(pyramid, color_view(path))
        if match is not None:
            aligned.append(match[0])
    if len(aligned) < len(sample) // 2:
        raise ValueError('Too few normal boards align with the reference')
    template = np.median(np.stack(aligned), axis=0).astype(np.uint8)
    image = BytesIO()
    Image.fromarray(template).save(image, format='JPEG', quality=92, subsampling=0)
    # Fit calibration against the same decoded template that is deployed.
    template = np.asarray(Image.open(BytesIO(image.getvalue())).convert('RGB'))
    pyramid = [gray(template, s) for s in (96, 192)]
    reference = blurred(template)
    maps = []
    for path in split['calibration']['paths']:
        match = register(pyramid, color_view(path))
        if match is not None:
            maps.append(cv2.resize(residual(match[0], reference), (128, 128), interpolation=cv2.INTER_AREA))
    if len(maps) < 2:
        raise ValueError('Too few registered calibration images')
    center, upper = np.quantile(maps, [.5, .9], axis=0)
    stats = BytesIO()
    np.savez_compressed(stats, center=center.astype(np.float16), spread=(upper - center).astype(np.float16))
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as src, ZipFile(output, 'w') as dst:
        recipe = json.loads(src.read('recipe.json'))
        trial = json.loads(src.read('trial.json'))
        if recipe.get('preprocessing') != 'full-frame' or trial['policy'] != 'fine-context':
            raise ValueError('Expected a full-frame fine-context bank')
        for item in src.infolist():
            if item.filename in ('trial.json', 'fine.npz.xz', 'recipe.json', 'normal.npz'):
                continue
            write_member(dst, item.filename, src.read(item), item.compress_type)
        with np.load(BytesIO(src.read('normal.npz')), allow_pickle=False) as fields:
            normal = BytesIO()
            np.savez_compressed(normal, **{k: fields[k] for k in fields.files if not k.startswith('fine_')})
        recipe.update(localization='registered-context-v1', build_aligned=len(aligned), cal_aligned=len(maps))
        for name, data in [('normal.npz', normal.getvalue()), ('recipe.json', json.dumps(recipe).encode()),
                           ('reference.jpg', image.getvalue()), ('reference.npz', stats.getvalue())]:
            write_member(dst, name, data, ZIP_STORED)
    if output.tell() > 600 * 1024:
        raise ValueError('Registered bank exceeds 600 KiB')
    return output.getvalue()


class RegisteredPredictor(Predictor):
    def __init__(self, payload, device):
        recipe = replace(RECIPES[METHOD], maps={'mid': .3, 'deep': .2})
        super().__init__(payload, METHOD, device, recipe=recipe)
        with ZipFile(BytesIO(payload)) as src:
            template = np.asarray(Image.open(BytesIO(src.read('reference.jpg'))).convert('RGB'))
            self.pyramid = [gray(template, s) for s in (96, 192)]
            self.template = blurred(template)
            with np.load(BytesIO(src.read('reference.npz')), allow_pickle=False) as fields:
                self.center, self.spread = [cv2.resize(fields[k].astype(np.float32), SIZE) for k in ('center', 'spread')]

    def aligned_map(self, rgb):
        match = register(self.pyramid, rgb)
        if match is None:
            return None
        aligned, warp, reverse = match
        distance = residual(aligned, self.template)
        z = np.maximum(distance - self.center, 0) / (self.spread + 2.)
        canonical = 3. * np.log1p(z)
        original = cv2.warpAffine(canonical, warp, SIZE, flags=cv2.INTER_LINEAR)
        if reverse:
            original = cv2.flip(original, -1)
        return cv2.resize(original, (224, 224), interpolation=cv2.INTER_AREA)

    def predict_image(self, path, encoder, device):
        low, high = full_frame_views(path)
        layers = encode_tensors(low.unsqueeze(0), encoder[0], device, True)
        coarse = features_from_layers({'layer2': layers['layer2']})
        raw = {'coarse': self.raw_head('coarse', coarse)}
        mid, deep = encode_dino(high.unsqueeze(0), encoder[1], device)
        raw.update(mid=self.raw_head('mid', mid), deep=self.raw_head('deep', deep))
        images = {h: self.image_head(h, raw[h]) for h in self.recipe.image}
        maps = {h: self.map_head(h, raw[h], (224, 224)) for h in self.recipe.maps}
        detail = self.aligned_map(color_view(path))
        maps['fine'] = (.6 * maps['mid'] + .4 * maps['deep'] if detail is None
                        else torch.as_tensor(detail, device=device).unsqueeze(0))
        image, heatmap = fuse('fine-context', images, maps)
        return image.cpu().numpy(), heatmap.cpu().numpy()
