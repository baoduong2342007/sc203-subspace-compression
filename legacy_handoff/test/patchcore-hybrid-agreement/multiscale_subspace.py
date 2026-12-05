"""Multi-resolution normal-patch and global-residual subspace density on ViT-S/14 and ViT-B/14."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image
import timm
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from raw_scores import crop, normalized_resize

METHOD = 'multiscale-subspace-b14'
SMALL_METHOD = 'multiscale-subspace-s14'
DUAL_METHOD = 'multiscale-subspace-b14-b16'
V2_METHOD = 'multiscale-subspace-v2-b14'
V2_SMALL_METHOD = 'multiscale-subspace-v2-s14'
V2_DUAL_METHOD = 'multiscale-subspace-v2-dual'
BACKBONE = 'vit_base_patch14_reg4_dinov2.lvd142m'
SMALL_BACKBONE = 'vit_small_patch14_reg4_dinov2.lvd142m'
SIZES = (392, 784)
BLOCKS = (5, 7, 9)
V2_BLOCKS = (5, 6, 7, 8, 9)
EARLY_BLOCKS = (1, 3)
V2_ALL_392_BLOCKS = (1, 3, 5, 6, 7, 8, 9)
ENCODER_FILE = 'dinov2-base-reg4-block10-fp16.safetensors'
SMALL_ENCODER_FILE = 'dinov2-small-reg4-block10-fp16.safetensors'
V3_BACKBONE = 'vit_base_patch16_dinov3.lvd1689m'
V3_BLOCKS = (5, 8, 11)
V3_FILE = 'dinov3-base-block12-fp16.safetensors'
V3_SIZE = 768

ALL_SUPPORTED_METHODS = (
    METHOD, SMALL_METHOD, DUAL_METHOD,
    V2_METHOD, V2_SMALL_METHOD, V2_DUAL_METHOD,
)

ARCH_SPECS = {
    's14': dict(method=SMALL_METHOD, v2_method=V2_SMALL_METHOD, backbone=SMALL_BACKBONE,
                encoder_file=SMALL_ENCODER_FILE, tail_cap=144, context_dims=36, n_centers=256),
    'b14': dict(method=METHOD, v2_method=V2_METHOD, backbone=BACKBONE,
                encoder_file=ENCODER_FILE, tail_cap=224, context_dims=48, n_centers=320),
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def encoder_model(backbone):
    return timm.create_model(backbone, pretrained=False, dynamic_img_size=True)


def prepare_encoder(directory, *, arch='b14', v3=False):
    from huggingface_hub import hf_hub_download
    directory.mkdir(parents=True, exist_ok=True)
    if v3:
        backbone, blocks, filename = V3_BACKBONE, V3_BLOCKS, V3_FILE
    else:
        spec = ARCH_SPECS[arch]
        backbone, blocks, filename = spec['backbone'], BLOCKS, spec['encoder_file']
    target = directory / filename
    if not target.exists():
        source = hf_hub_download('timm/' + backbone, 'model.safetensors', local_files_only=True)
        model = encoder_model(backbone)
        model.load_state_dict(load_file(source))
        model.blocks = model.blocks[:max(blocks) + 1]
        tmp = target.with_suffix('.tmp')
        save_file(model.half().state_dict(), str(tmp))
        tmp.replace(target)
    return target


def load_encoder(path, device, digest, *, arch='b14', v3=False):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Shared ViT encoder checksum mismatch')
    backbone = V3_BACKBONE if v3 else ARCH_SPECS[arch]['backbone']
    blocks = V3_BLOCKS if v3 else BLOCKS
    model = encoder_model(backbone)
    model.blocks = model.blocks[:max(blocks) + 1]
    model.load_state_dict(load_file(str(path)), assign=True)
    return model.eval().requires_grad_(False).to(device)


def views(path, sizes=SIZES, preprocessing='full-frame'):
    with Image.open(path) as image:
        rgb = image if image.mode == 'RGB' else image.convert('RGB')
        if preprocessing == 'center-crop':
            return tuple(crop(rgb, round(side * 8 / 7), side) for side in sizes)
        if preprocessing != 'full-frame':
            raise ValueError(f'Unknown preprocessing: {preprocessing}')
        return tuple(normalized_resize(rgb, side) for side in sizes)


def views_device(path, sizes=SIZES, preprocessing='full-frame', device=None):
    """Exact PIL views() transferred to target device."""
    tensors = views(path, sizes, preprocessing)
    if device is None:
        return tensors
    return tuple(v.to(device, dtype=torch.float16) for v in tensors)


def features(encoder, images, device, blocks=BLOCKS):
    levels = encoder.forward_intermediates(images.to(device, dtype=torch.float16), indices=list(blocks),
                                          norm=False, stop_early=True, output_fmt='NLC', intermediates_only=True)
    return sum(t.float() for t in levels) / len(levels)


def features_with_prefix(encoder, images, device, blocks=BLOCKS):
    """Extract averaged spatial tokens plus layer-normalized mean prefix tokens in one forward pass."""
    levels = encoder.forward_intermediates(images.to(device, dtype=torch.float16), indices=list(blocks),
                                           norm=False, stop_early=True, output_fmt='NLC',
                                           intermediates_only=True, return_prefix_tokens=True)
    tokens = sum(t[0].float() for t in levels) / len(levels)
    prefix = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in levels) / len(levels)
    return tokens, prefix


def global_descriptor(prefix, tokens):
    return torch.cat([F.normalize(prefix.float(), dim=-1), F.normalize(tokens.float().mean(1), dim=-1)], dim=-1)


def early_descriptor(early_tokens):
    """Photometric and contrast-sensitive normal summary from early ViT blocks (1, 3)."""
    return torch.cat([
        F.normalize(early_tokens.float().mean(1), dim=-1),
        F.normalize(early_tokens.float().std(1), dim=-1),
    ], dim=-1)


def features_v2_392(encoder, images, device):
    """Single 392px forward pass returning averaged mid-deep tokens plus deep & early global descriptors."""
    levels = encoder.forward_intermediates(
        images.to(device, dtype=torch.float16), indices=list(V2_ALL_392_BLOCKS),
        norm=False, stop_early=True, output_fmt='NLC', intermediates_only=True, return_prefix_tokens=True,
    )
    early_tok = 0.5 * (levels[0][0].float() + levels[1][0].float())
    deep_tok = sum(t[0].float() for t in levels[2:]) / len(levels[2:])
    deep_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in levels[2:]) / len(levels[2:])
    return deep_tok, global_descriptor(deep_pref, deep_tok), early_descriptor(early_tok)


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 2.0) -> torch.Tensor:
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode='replicate'), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode='replicate'), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def multi_quantile_map_score(heatmap: torch.Tensor) -> torch.Tensor:
    flat = heatmap.flatten(1)
    n_pix = flat.shape[1]
    k02 = max(1, round(n_pix * 0.002))
    k10 = max(1, round(n_pix * 0.010))
    k30 = max(1, round(n_pix * 0.030))
    return (
        0.55 * flat.topk(k02, dim=1).values.mean(1)
        + 0.30 * flat.topk(k10, dim=1).values.mean(1)
        + 0.15 * flat.topk(k30, dim=1).values.mean(1)
    )


def quantize_columns(x):
    scale = (x.abs().amax(0) / 127).clamp_min(1e-7)
    return (x / scale).round().clamp(-127, 127).to(torch.int8).cpu().numpy(), scale.cpu().numpy().astype(np.float16)


def fit_head(rows, tail_cap=224, context_dims=48, n_centers=320):
    rows = rows.float()
    mu = rows.mean(0)
    x = rows - mu
    values, vectors = torch.linalg.eigh((x.T @ x / len(x)).double())
    values = values.float().clamp_min(1e-8)
    vectors = vectors.float()
    cutoff = int(torch.searchsorted(values.cumsum(0), .01 * values.sum())) + 1
    indices = torch.linspace(0, cutoff - 1, min(tail_cap, cutoff), device=x.device).round().long()
    residual_basis = vectors[:, indices]
    context_basis = vectors[:, -context_dims:] / values[-context_dims:].pow(.25)
    matrix, scales = quantize_columns(torch.cat([residual_basis, context_basis], dim=1))
    approx = torch.from_numpy(matrix[:, -context_dims:]).to(x.device).float() * torch.from_numpy(scales[-context_dims:]).to(x.device)
    z = x @ approx
    rng = torch.Generator(device=x.device).manual_seed(0)
    centers = z[torch.randperm(len(z), generator=rng, device=x.device)[:min(n_centers, len(z))]].clone()
    for _ in range(10):
        sums = torch.zeros_like(centers)
        counts = centers.new_zeros((len(centers), 1))
        for block in z.split(4096):
            ids = torch.cdist(block, centers).argmin(1)
            weights = F.one_hot(ids, len(centers)).to(z.dtype)
            sums += weights.T @ block
            counts += weights.sum(0)[:, None]
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return dict(mu=mu.cpu().numpy().astype(np.float16), matrix=matrix, scales=scales,
                centers=centers.cpu().numpy().astype(np.float16), context_dims=np.int32(context_dims))


def fit_global_head(build_desc, cal_desc, cal_map_scores, *, k_keep=24, weight=0.06):
    """Fit a compact INT8 global subspace residual scorer alongside patch peak scores."""
    build_desc = build_desc.float()
    mu = build_desc.mean(0)
    _, sv, vt = torch.linalg.svd(build_desc - mu, full_matrices=False)
    k = min(k_keep, len(sv) - 1, build_desc.shape[1] - 1)
    basis = vt[:k].T
    g_matrix, g_scales = quantize_columns(basis)
    proj = (torch.from_numpy(g_matrix).to(build_desc.device).float()
            * torch.from_numpy(g_scales).to(build_desc.device).float())

    def residual(desc):
        d = desc.float() - mu
        p = d @ proj
        return (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()

    cal_res = residual(cal_desc)
    r50, r90 = torch.quantile(cal_res, cal_res.new_tensor([.50, .90]))
    m50, m90 = torch.quantile(cal_map_scores.float(), cal_map_scores.new_tensor([.50, .90]))
    stats = np.array([float(m50), float((m90 - m50).clamp_min(1e-3)),
                      float(r50), float((r90 - r50).clamp_min(1e-4)), float(weight)], dtype=np.float32)
    return dict(mu=mu.cpu().numpy().astype(np.float16), matrix=g_matrix, scales=g_scales, stats=stats)


class GlobalHead:
    def __init__(self, fields, device):
        self.mu = torch.as_tensor(fields['mu'], device=device).float()
        self.proj = (torch.as_tensor(fields['matrix'], device=device).float()
                     * torch.as_tensor(fields['scales'], device=device).float())
        st = fields['stats'].astype(np.float32)
        self.m50, self.miqr, self.r50, self.riqr, self.weight = (float(v) for v in st)

    def fuse(self, map_score, desc):
        d = desc.float() - self.mu
        p = d @ self.proj
        res = (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()
        zm = (map_score.float() - self.m50) / self.miqr
        zr = (res - self.r50) / self.riqr
        return zm + self.weight * zr


def _fit_pca_res(desc, k_keep):
    desc = desc.float()
    mu = desc.mean(0)
    _, sv, vt = torch.linalg.svd(desc - mu, full_matrices=False)
    k = min(k_keep, len(sv) - 1, desc.shape[1] - 1)
    mat, sc = quantize_columns(vt[:k].T)
    proj = torch.from_numpy(mat).to(desc.device).float() * torch.from_numpy(sc).to(desc.device).float()

    def res_fn(x):
        d = x.float() - mu
        p = d @ proj
        return (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()

    return mu, mat, sc, res_fn


def fit_global_head_v2(build_deep, build_early, cal_deep, cal_early, cal_hm, *, k_deep=14, k_early=10, w_deep=0.20, w_early=0.16, hinge=0.50):
    """Fit early (1,3) + deep (5..9) global subspace residuals calibrated on normal multi-quantile map scores."""
    mu_d, mat_d, sc_d, fn_d = _fit_pca_res(build_deep, k_deep)
    mu_e, mat_e, sc_e, fn_e = _fit_pca_res(build_early, k_early)
    cd = fn_d(cal_deep)
    ce = fn_e(cal_early)
    cm = multi_quantile_map_score(cal_hm)
    m50, m90 = torch.quantile(cm, cm.new_tensor([.50, .90]))
    d50, d90 = torch.quantile(cd, cd.new_tensor([.50, .90]))
    e50, e90 = torch.quantile(ce, ce.new_tensor([.50, .90]))
    stats = np.array([
        float(m50), float((m90 - m50).clamp_min(1e-3)),
        float(d50), float((d90 - d50).clamp_min(1e-4)),
        float(e50), float((e90 - e50).clamp_min(1e-4)),
        float(w_deep), float(w_early), float(hinge),
    ], dtype=np.float32)
    return dict(
        mu_d=mu_d.cpu().numpy().astype(np.float16), mat_d=mat_d, sc_d=sc_d,
        mu_e=mu_e.cpu().numpy().astype(np.float16), mat_e=mat_e, sc_e=sc_e,
        stats=stats,
    )


class GlobalHeadV2:
    def __init__(self, fields, device):
        self.mu_d = torch.as_tensor(fields['mu_d'], device=device).float()
        self.proj_d = (torch.as_tensor(fields['mat_d'], device=device).float()
                       * torch.as_tensor(fields['sc_d'], device=device).float())
        self.mu_e = torch.as_tensor(fields['mu_e'], device=device).float()
        self.proj_e = (torch.as_tensor(fields['mat_e'], device=device).float()
                       * torch.as_tensor(fields['sc_e'], device=device).float())
        st = fields['stats'].astype(np.float32)
        self.m50, self.miqr, self.d50, self.diqr, self.e50, self.eiqr, self.wd, self.we, self.hinge = (float(v) for v in st)

    def fuse(self, heatmap, deep_desc, early_desc):
        def _res(x, mu, proj):
            d = x.float() - mu
            p = d @ proj
            return (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()

        zm = (multi_quantile_map_score(heatmap) - self.m50) / self.miqr
        zd = (_res(deep_desc, self.mu_d, self.proj_d) - self.d50) / self.diqr
        ze = (_res(early_desc, self.mu_e, self.proj_e) - self.e50) / self.eiqr
        return zm + self.wd * F.softplus(zd - self.hinge) + self.we * F.softplus(ze - self.hinge)


class Head:
    def __init__(self, fields, device, *, fp16_gemm=False):
        self.fp16_gemm = fp16_gemm
        self.mu = torch.as_tensor(fields['mu'], device=device).float()
        self.basis = (torch.as_tensor(fields['matrix'], device=device).float()
                      * torch.as_tensor(fields['scales'], device=device).float())
        self.mu_h = self.mu.half()
        self.basis_h = self.basis.half()
        self.centers = torch.as_tensor(fields['centers'], device=device).float()
        self.centers_sq = self.centers.square().sum(1)
        self.context_dims = int(fields['context_dims']) if 'context_dims' in fields else 48
        if 'cal' in fields:
            self.cal = torch.as_tensor(fields['cal'], device=device).float()

    def components(self, tokens):
        n, patches, _ = tokens.shape
        c = self.context_dims
        if self.fp16_gemm:
            projected = ((tokens.half() - self.mu_h) @ self.basis_h).float()
            residual = projected[..., :-c].square().mean(-1).sqrt()
            context = projected[..., -c:].reshape(-1, c)
            d2 = (context.square().sum(1, keepdim=True) + self.centers_sq[None, :] - 2.0 * (context @ self.centers.T)).clamp_min(0)
            nearest = d2.amin(1).sqrt()
        else:
            projected = (tokens - self.mu) @ self.basis
            residual = projected[..., :-c].square().mean(-1).sqrt()
            context = projected[..., -c:].reshape(-1, c)
            nearest = torch.cat([torch.cdist(b.contiguous(), self.centers).amin(1) for b in context.split(2048)])
        side = int(patches ** .5)
        return torch.stack([residual, nearest.reshape(n, patches)], 1).reshape(n, 2, side, side)

    def standardized(self, tokens):
        rows = self.components(tokens)
        center, spread = F.interpolate(self.cal, rows.shape[-2:], mode='bilinear', align_corners=False)
        return (rows - center) / spread


def calibration(rows, alpha=0.25):
    # Blend position-specific and pooled normal quantiles so variable poses remain supported.
    q = torch.quantile(rows, rows.new_tensor([.50, .90]), dim=0)
    pooled = torch.quantile(rows.transpose(0, 1).flatten(1), rows.new_tensor([.50, .90]), dim=1)
    location = F.adaptive_avg_pool2d(q, (14, 14))
    levels = alpha * location + (1.0 - alpha) * pooled[:, :, None, None]
    return torch.stack([levels[0], (levels[1] - levels[0]).clamp_min(1e-4)]).cpu().numpy().astype(np.float16)


def pack(heads, category, encoder_sha, v3_sha=None, preprocessing='full-frame', *, arch='b14', global_head=None, version='v1'):
    key = 'v2_method' if version == 'v2' else 'method'
    base_method = ARCH_SPECS[arch][key]
    blocks = V2_BLOCKS if version == 'v2' else BLOCKS
    meta = dict(method=base_method, version=version, arch=arch, category=category,
                encoder_sha256=encoder_sha, sizes=SIZES, blocks=blocks, preprocessing=preprocessing)
    if version == 'v2':
        meta.update(early_blocks=EARLY_BLOCKS, blur_weight=0.25)
    sizes = SIZES
    if v3_sha:
        sizes = (*SIZES, V3_SIZE)
        method_dual = V2_DUAL_METHOD if version == 'v2' else DUAL_METHOD
        meta.update(method=method_dual, sizes=sizes, v3_blocks=V3_BLOCKS, v3_sha256=v3_sha)
    buf = BytesIO()
    with ZipFile(buf, 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr(ZipInfo('recipe.json'), json.dumps(meta), compress_type=ZIP_DEFLATED)
        for side, fields in zip(sizes, heads, strict=True):
            out = BytesIO()
            np.savez(out, **fields)
            archive.writestr(ZipInfo(f'{side}.npz'), out.getvalue(), compress_type=ZIP_DEFLATED)
        if global_head is not None:
            g_out = BytesIO()
            np.savez(g_out, **global_head)
            archive.writestr(ZipInfo('global-head.npz'), g_out.getvalue(), compress_type=ZIP_DEFLATED)
    cap = 600 * 1024 if v3_sha else 500 * 1024
    if buf.tell() > cap:
        raise ValueError(f'Class bank exceeds {cap // 1024} KiB cap: {buf.tell()} bytes')
    return buf.getvalue()


def tail_signature(parts):
    flat = parts.flatten(2)
    width = flat.shape[2]
    fine = flat.topk(max(1, round(width * .002)), dim=2).values.mean(2)
    broad = flat.topk(max(1, round(width * .01)), dim=2).values.mean(2)
    return .5 * (fine + broad), torch.quantile(flat, .8, dim=2)


def fit_image_calibration(signature):
    peaks, background = signature.unbind(dim=1)
    background_mean = background.mean(0)
    b = background - background_mean
    slope = ((b * (peaks - peaks.mean(0))).mean(0) / b.square().mean(0).clamp_min(1e-5)).clamp(0., 2.)
    slope *= .5
    adjusted = peaks - slope * b
    center, upper = torch.quantile(adjusted, adjusted.new_tensor([.5, .9]), dim=0)
    return torch.stack((background_mean, slope, center, (upper-center).clamp_min(.01))).cpu().numpy()


def add_image_calibration(payload, calibration_values):
    output = BytesIO()
    with ZipFile(BytesIO(payload)) as src, ZipFile(output, 'w') as dst:
        if 'image-cal.npy' in src.namelist():
            raise ValueError('The supplied bank already contains image calibration')
        for info in src.infolist():
            dst.writestr(info, src.read(info))
        buf = BytesIO()
        np.save(buf, calibration_values, allow_pickle=False)
        dst.writestr(ZipInfo('image-cal.npy'), buf.getvalue(), compress_type=ZIP_DEFLATED)
    if output.tell() > 600 * 1024:
        raise ValueError('Image-calibrated bank exceeds 600 KiB')
    return output.getvalue()


class Detector:
    def __init__(self, payload, device):
        self.heads = []
        with ZipFile(BytesIO(payload)) as archive:
            meta = json.loads(archive.read('recipe.json'))
            self.method = meta['method']
            self.version = meta.get('version', 'v2' if self.method in (V2_METHOD, V2_SMALL_METHOD, V2_DUAL_METHOD) else 'v1')
            self.dual = self.method in (DUAL_METHOD, V2_DUAL_METHOD)
            self.arch = meta.get('arch', 's14' if self.method in (SMALL_METHOD, V2_SMALL_METHOD) else 'b14')
            expected_blocks = V2_BLOCKS if self.version == 'v2' else BLOCKS
            sizes = (*SIZES, V3_SIZE) if self.dual else SIZES
            if (self.method not in ALL_SUPPORTED_METHODS
                    or tuple(meta['sizes']) != sizes or tuple(meta['blocks']) != expected_blocks):
                raise ValueError('Unsupported multiscale recipe')
            if self.dual and tuple(meta['v3_blocks']) != V3_BLOCKS:
                raise ValueError('Unsupported DINOv3 recipe')
            self.blocks = expected_blocks
            self.blur_weight = float(meta.get('blur_weight', 0.0))
            self.image_cal = None
            if 'image-cal.npy' in archive.namelist():
                values = np.load(BytesIO(archive.read('image-cal.npy')), allow_pickle=False)
                self.image_cal = torch.as_tensor(values, device=device).float()
            self.global_head = None
            if 'global-head.npz' in archive.namelist():
                with np.load(BytesIO(archive.read('global-head.npz')), allow_pickle=False) as gf:
                    gdict = dict(gf)
                    self.global_head = GlobalHeadV2(gdict, device) if 'mu_d' in gdict else GlobalHead(gdict, device)
            for side in sizes:
                with np.load(BytesIO(archive.read(f'{side}.npz')), allow_pickle=False) as fields:
                    self.heads.append(Head(fields, device, fp16_gemm=(self.version == 'v2')))

    def outputs(self, tokens, *, signature_only=False, global_desc=None, early_desc=None, out_size=(224, 224)):
        maps, signatures = [], []
        for head, rows in zip(self.heads, tokens, strict=True):
            parts = head.standardized(rows)
            maps.append(.82 * parts[:, :1] + .18 * parts[:, 1:])
            if signature_only or self.image_cal is not None:
                signatures.append(tail_signature(parts))
        maps = [F.interpolate(m, out_size, mode='bilinear', align_corners=False)[:, 0] for m in maps]
        coarse, fine = maps[:2]
        heatmap = .4 * coarse + .6 * fine
        if self.dual:
            heatmap = .60 * heatmap + .40 * maps[2]
        if self.blur_weight > 0.0 and not signature_only:
            scale = max(1.0, out_size[0] / 224.0)
            k_size = 2 * max(1, round(scale)) + 1
            heatmap = (1.0 - self.blur_weight) * heatmap + self.blur_weight * gaussian_blur_separable(heatmap, k_size=k_size, sigma=2.0 * scale)
        topk_n = max(1, round(100 * (out_size[0] * out_size[1]) / (224 * 224)))
        score = heatmap.flatten(1).topk(topk_n, dim=1).values.mean(1)
        if signatures:
            backgrounds = torch.quantile(heatmap.flatten(1), .8, dim=1)
            signatures.append((score[:, None], backgrounds[:, None]))
            peaks, background = [torch.cat(items, dim=1) for items in zip(*signatures, strict=True)]
            if signature_only:
                return torch.stack((peaks, background), dim=1)
            normal_bg, slope, center, scale = self.image_cal
            z = (peaks - slope * (background - normal_bg) - center) / scale
            branches = z[:, :-1]
            score = .40 * z[:, -1] + .35 * branches.mean(1) + .25 * branches.topk(2, dim=1).values.mean(1)
        elif isinstance(self.global_head, GlobalHeadV2) and global_desc is not None and early_desc is not None:
            score = self.global_head.fuse(heatmap, global_desc, early_desc)
        elif self.global_head is not None and global_desc is not None:
            score = self.global_head.fuse(score, global_desc)
        return score, heatmap

    def score_features(self, tokens, *, global_desc=None, early_desc=None, out_size=(224, 224)):
        return self.outputs(tokens, global_desc=global_desc, early_desc=early_desc, out_size=out_size)

    def predict(self, batch, encoder, device, v3_encoder=None, *, out_size=(224, 224)):
        if self.version == 'v2':
            tok0, desc, edesc = features_v2_392(encoder, batch[0], device)
            tokens = [tok0, features(encoder, batch[1], device, self.blocks)]
        else:
            tok0, prefix = features_with_prefix(encoder, batch[0], device)
            tokens = [tok0, features(encoder, batch[1], device)]
            desc = global_descriptor(prefix, tok0) if self.global_head is not None else None
            edesc = None
        if self.dual:
            tokens.append(features(v3_encoder, batch[2], device, V3_BLOCKS))
        return self.score_features(tokens, global_desc=desc, early_desc=edesc, out_size=out_size)


def predict_file(path, payload, metadata, encoder_dir, device):
    arch = metadata.get('arch', 's14' if metadata.get('method') in (SMALL_METHOD, V2_SMALL_METHOD) else 'b14')
    enc_file = ARCH_SPECS[arch]['encoder_file']
    encoder = load_encoder(Path(encoder_dir) / enc_file, device, metadata['encoder_sha256'], arch=arch)
    model = Detector(payload, device)
    v3_encoder = None
    if model.dual:
        v3_encoder = load_encoder(Path(encoder_dir) / V3_FILE, device, metadata['v3_sha256'], v3=True)
    batch = [x[None] for x in views_device(path, metadata['sizes'], metadata.get('preprocessing', 'full-frame'), device)]
    score, heatmap = model.predict(batch, encoder, device, v3_encoder)
    return score.cpu().numpy(), heatmap.cpu().numpy()
