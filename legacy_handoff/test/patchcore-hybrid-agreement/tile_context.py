"""Use the full-frame DINO banks on four overlapping crops with normal-only calibration."""
from io import BytesIO
import json
from zipfile import ZIP_LZMA, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from advanced import encode_dino, smooth
from balanced_maps import adjust_scores
from optimize_banks import write_member
from raw_scores import normalized_resize

SIDE = 224
CROP = 126
STEP = SIDE - CROP
ORIGINS = ((0, 0), (0, STEP), (STEP, 0), (STEP, STEP))


def tile_inputs(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        w, h = rgb.size
        crops = []
        for y, x in ORIGINS:
            box = (round(x * w / SIDE), round(y * h / SIDE),
                   round((x + CROP) * w / SIDE), round((y + CROP) * h / SIDE))
            crops.append(normalized_resize(rgb.crop(box), 392))
        return torch.stack(crops)


def window(device):
    edge = torch.arange(CROP - STEP, device=device, dtype=torch.float32)
    ramp = (edge + .5) / len(edge)
    axis = torch.ones(CROP, device=device)
    axis[STEP:] = ramp.flip(0)
    return axis[:, None] * axis[None, :]


def tile_map(path, model, dino, device, weight):
    blocks = []
    for pair in tile_inputs(path).split(2):
        mid, deep = encode_dino(pair, dino, device)
        mid = model.raw_head('mid', mid) / model.stats['mid_dispersion']
        deep = model.raw_head('deep', deep) / model.stats['deep_dispersion']
        scores = adjust_scores(.6 * mid + .4 * deep, (28, 28), 19, .5)
        blocks.append(smooth(scores, 28, (CROP, CROP), 1.6))
    fused = weight.new_zeros((SIDE, SIDE))
    for tile, (y, x) in zip(torch.cat(blocks), ORIGINS, strict=True):
        oriented = weight
        if y:
            oriented = oriented.flip(0)
        if x:
            oriented = oriented.flip(1)
        fused[y:y + CROP, x:x + CROP] += tile * oriented
    return fused


class TileCalibration:
    def __init__(self, payload, device):
        with np.load(BytesIO(payload), allow_pickle=False) as fields:
            levels = torch.as_tensor(fields['levels'].astype(np.float32), device=device)
        self.center, self.scale = F.interpolate(levels.unsqueeze(0), (SIDE, SIDE), mode='bilinear',
                                                align_corners=False)[0]
        self.weight = window(device)

    def combine(self, path, model, dino, device, base):
        raw = tile_map(path, model, dino, device, self.weight)
        local = (raw - self.center) / self.scale.clamp_min(1e-4)
        return .5 * base + .5 * local


def fit_tiles(payload, paths, encoder, device):
    from search_50 import TrialPredictor
    model = TrialPredictor(payload, device)
    if model.policy != 'fine-context' or model.tile_calibration is not None or model.detail448:
        raise ValueError('Expected a baseline fine-context archive')
    weight = window(device)
    maps = torch.stack([tile_map(p, model, encoder, device, weight) for p in paths])
    quantiles = torch.quantile(maps, maps.new_tensor([.5, .9]), dim=0)
    center, upper = F.avg_pool2d(quantiles, 16).unbind()
    spread = upper - center
    scale = spread + .5 * spread.median().clamp_min(.001)
    normal = BytesIO()
    np.savez_compressed(normal, levels=torch.stack((center, scale)).cpu().numpy().astype(np.float16))
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as src, ZipFile(output, 'w') as dst:
        if json.loads(src.read('recipe.json')).get('preprocessing') != 'full-frame':
            raise ValueError('Tile calibration requires a full-frame bank')
        for item in src.infolist():
            data = src.read(item)
            if item.filename == 'normal.npz':
                # Compress all calibration arrays together, including their repeated headers.
                plain = BytesIO()
                with np.load(BytesIO(data), allow_pickle=False) as fields:
                    np.savez(plain, **dict(fields))
                write_member(dst, item.filename, plain.getvalue(), ZIP_LZMA)
            else:
                write_member(dst, item.filename, data, item.compress_type)
        write_member(dst, 'tile-calibration.npz', normal.getvalue(), ZIP_STORED)
    if output.tell() > 600 * 1024:
        raise ValueError('Tiled bank exceeds 600 KiB')
    return output.getvalue()
