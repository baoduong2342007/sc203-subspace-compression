"""Unsupervised DINOv2 foreground masking (PC1-Otsu + Border-Route Conservative Fusion + Occupancy Prior)
and quantitative background-FP / GT-region-loss audits.

All mask parameters are fitted STRICTLY on `build/good` tokens (zero test leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from .calibration import KMeansRouter


def _otsu_threshold_1d(values: np.ndarray, n_bins: int = 256) -> float:
    """Exact 1D Otsu threshold on finite float array."""
    v = np.asarray(values, dtype=np.float64)
    v_min, v_max = float(v.min()), float(v.max())
    if v_max <= v_min + 1e-12:
        return v_min
    hist, bin_edges = np.histogram(v, bins=n_bins, range=(v_min, v_max))
    hist = hist.astype(np.float64)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    total = float(hist.sum())
    if total <= 0.0:
        return 0.5 * (v_min + v_max)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    best = int(np.argmax(between))
    return float(0.5 * (centers[best] + centers[best + 1]))


def _outer_ring_mask(h_p: int, w_p: int, width: int = 1) -> np.ndarray:
    ring = np.zeros((h_p, w_p), dtype=bool)
    bw = max(1, min(int(width), min(h_p, w_p) // 2))
    ring[:bw, :] = True
    ring[-bw:, :] = True
    ring[:, :bw] = True
    ring[:, -bw:] = True
    return ring


@dataclass
class ForegroundMaskModel:
    """Frozen build-only unsupervised foreground masker on fine patch grid `(H_p, W_p)`."""

    mu: np.ndarray                     # (D,) float32
    v1: np.ndarray                     # (D,) float32 sign-oriented PC1 (border < interior)
    otsu_thr: float                    # frozen build-good Otsu threshold
    bg_routes: np.ndarray              # (K,) bool routes corroborating background
    route_enrichment: np.ndarray       # (K,) float32 P(k|ring)/P(k)
    route_pc1_mean: np.ndarray         # (K,) float32 mean PC1 per route on build
    build_occupancy: np.ndarray        # (H_p, W_p) float32 foreground frequency on build/good
    border_median_pc1: float
    interior_median_pc1: float
    dilate_patches: int = 1
    occupancy_prior_thr: float = 0.50
    use_occupancy_prior: bool = False

    def deployed_bytes(self) -> int:
        # mu (fp16) + v1 (fp16) + otsu (4B) + bg_routes (K B) + optional occupancy mask (H*W bits)
        base = int(self.mu.size * 2 + self.v1.size * 2 + 4 + self.bg_routes.size)
        if self.use_occupancy_prior:
            base += int(math.ceil(self.build_occupancy.size / 8.0))
        return base

    @classmethod
    def fit(
        cls,
        build_tokens_4d: np.ndarray | torch.Tensor,
        router: KMeansRouter,
        device: torch.device,
        *,
        max_samples: int = 65536,
        dilate_patches: int = 1,
        use_occupancy_prior: bool = False,
        occupancy_prior_thr: float = 0.50,
        seed: int = 0,
    ) -> "ForegroundMaskModel":
        """Fit PC1-Otsu + Border-Route background corroboration + build occupancy strictly on `build/good`."""
        n_imgs, h_p, w_p, dim = [int(s) for s in build_tokens_4d.shape]
        n_patches = h_p * w_p
        ring = _outer_ring_mask(h_p, w_p, width=1)
        ring_flat = ring.ravel()
        rng = np.random.default_rng(seed)

        # 1. Image-balanced sample for Float64 PC1
        per_img = max(1, min(n_patches, math.ceil(max_samples / max(n_imgs, 1))))
        chunks = []
        ring_flags = []
        for i in range(n_imgs):
            arr = np.asarray(build_tokens_4d[i], dtype=np.float32).reshape(n_patches, dim)
            if per_img < n_patches:
                pids = rng.choice(n_patches, per_img, replace=False)
                chunks.append(arr[pids])
                ring_flags.append(ring_flat[pids])
            else:
                chunks.append(arr)
                ring_flags.append(ring_flat)
        samp = np.concatenate(chunks, axis=0)[:max_samples]
        is_ring = np.concatenate(ring_flags, axis=0)[:max_samples]

        samp_t = torch.as_tensor(samp, device=device, dtype=torch.float64)
        mu64 = samp_t.mean(dim=0)
        centered = samp_t - mu64
        cov = (centered.T @ centered) / float(max(samp_t.shape[0] - 1, 1))
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        v1 = evecs[:, -1]  # largest eigenvector

        proj = (centered @ v1).cpu().numpy()
        b_med = float(np.median(proj[is_ring])) if is_ring.any() else float(np.median(proj))
        i_med = float(np.median(proj[~is_ring])) if (~is_ring).any() else float(np.median(proj))
        # Orient sign so border median < interior median (background negative, foreground positive)
        if b_med > i_med:
            v1 = -v1
            proj = -proj
            b_med, i_med = -b_med, -i_med

        otsu_thr = _otsu_threshold_1d(proj, n_bins=256)

        # 2. Border-route enrichment & per-route PC1 mean across build images
        k_num = router.num_clusters
        total_cnt = np.zeros(k_num, dtype=np.float64)
        ring_cnt = np.zeros(k_num, dtype=np.float64)
        pc1_sum = np.zeros(k_num, dtype=np.float64)
        mu32 = mu64.float()
        v1_32 = v1.float()

        # Pass over up to 200 build images evenly spaced for exact route stats & build occupancy
        img_ids = np.linspace(0, n_imgs - 1, min(n_imgs, 200)).round().astype(int)
        img_ids = np.unique(img_ids)
        route_grid_cache: list[tuple[np.ndarray, np.ndarray]] = []

        for idx in img_ids:
            blk = torch.as_tensor(np.asarray(build_tokens_4d[idx]), device=device, dtype=torch.float32)
            flat = blk.reshape(n_patches, dim)
            a = ((flat - mu32) @ v1_32).cpu().numpy()
            r_ids_t, _, _ = router.route_flat(flat, device, top_m=1)
            r_ids = r_ids_t[:, 0].cpu().numpy()
            route_grid_cache.append((a.reshape(h_p, w_p), r_ids.reshape(h_p, w_p)))

            for k in range(k_num):
                mk = (r_ids == k)
                if mk.any():
                    total_cnt[k] += float(mk.sum())
                    ring_cnt[k] += float((mk & ring_flat).sum())
                    pc1_sum[k] += float(a[mk].sum())

        p_k = total_cnt / max(total_cnt.sum(), 1.0)
        p_k_ring = ring_cnt / max(ring_cnt.sum(), 1.0)
        enrichment = p_k_ring / np.maximum(p_k, 1e-8)
        route_pc1_mean = np.where(total_cnt > 0, pc1_sum / np.maximum(total_cnt, 1.0), 0.0)

        # A route corroborates background if its mean PC1 is below Otsu AND it has meaningful border presence
        # (handles both 50%-bg PCB mats where E_k ~ 1.5-2.5 and 85%-bg macaroni mats where E_k maxes out at ~1.18!)
        bg_routes = (route_pc1_mean < otsu_thr) & ((enrichment >= 1.10) | (p_k_ring >= 0.08))

        # 3. Compute build-good foreground occupancy prior on the cached build images
        occ = np.zeros((h_p, w_p), dtype=np.float64)
        struct3 = np.ones((3, 3), dtype=bool)
        for a_hw, r_hw in route_grid_cache:
            conf_bg = (a_hw < otsu_thr) & bg_routes[r_hw]
            fg = ~conf_bg
            fg = ndimage.binary_closing(fg, structure=struct3)
            if dilate_patches > 0:
                fg = ndimage.binary_dilation(fg, structure=struct3, iterations=dilate_patches)
            occ += fg.astype(np.float64)
        occ /= float(max(len(route_grid_cache), 1))

        return cls(
            mu=mu32.cpu().numpy(),
            v1=v1_32.cpu().numpy(),
            otsu_thr=float(otsu_thr),
            bg_routes=bg_routes.astype(bool),
            route_enrichment=enrichment.astype(np.float32),
            route_pc1_mean=route_pc1_mean.astype(np.float32),
            build_occupancy=occ.astype(np.float32),
            border_median_pc1=float(b_med),
            interior_median_pc1=float(i_med),
            dilate_patches=int(dilate_patches),
            occupancy_prior_thr=float(occupancy_prior_thr),
            use_occupancy_prior=bool(use_occupancy_prior),
        )

    def predict_native_masks(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        router: KMeansRouter,
        device: torch.device,
        *,
        image_batch: int = 16,
    ) -> np.ndarray:
        """Predict dilated foreground masks `(N, H_p, W_p)` bool on native fine patch grid."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        mu_t = torch.as_tensor(self.mu, device=device, dtype=torch.float32)
        v1_t = torch.as_tensor(self.v1, device=device, dtype=torch.float32)
        struct3 = np.ones((3, 3), dtype=bool)
        prior_fg = (self.build_occupancy >= self.occupancy_prior_thr) if self.use_occupancy_prior else None

        out = np.zeros((n_imgs, h_p, w_p), dtype=bool)
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            flat = blk.reshape(-1, dim)
            a = ((flat - mu_t) @ v1_t).reshape(bsz, h_p, w_p).cpu().numpy()
            r_ids_t, _, _ = router.route_flat(flat, device, top_m=1)
            r_ids = r_ids_t[:, 0].reshape(bsz, h_p, w_p).cpu().numpy()

            for b in range(bsz):
                conf_bg = (a[b] < self.otsu_thr) & self.bg_routes[r_ids[b]]
                fg = ~conf_bg
                # Close small holes inside object; NO opening / NO largest-component drop!
                fg = ndimage.binary_closing(fg, structure=struct3)
                if self.dilate_patches > 0:
                    fg = ndimage.binary_dilation(fg, structure=struct3, iterations=self.dilate_patches)
                if prior_fg is not None:
                    fg = fg | prior_fg
                out[start + b] = fg
        return out


def upsample_foreground_masks(
    native_fg_masks: np.ndarray,
    out_size: tuple[int, int] = (224, 224),
    device: torch.device | None = None,
) -> torch.Tensor:
    """Upsample `(N, H_p, W_p)` boolean masks to `(N, H, W)` float32 in `[0, 1]`."""
    m = torch.as_tensor(native_fg_masks.astype(np.float32), device=device).unsqueeze(1)
    # Bilinear gives smooth boundary falloff in [0, 1] without sharp staircase edges
    up = F.interpolate(m, size=out_size, mode="bilinear", align_corners=False).squeeze(1)
    return up.clamp(0.0, 1.0)


def apply_foreground_attenuation(
    fused_maps: torch.Tensor,
    fg_masks_up: torch.Tensor,
    *,
    gamma: float = 0.2,
) -> torch.Tensor:
    """Apply Codex-safe positive-part attenuation AFTER upsampling & blur:

        A_gamma(x) = max(M(x), 0) * [gamma + (1 - gamma) * F(x)]

    Using identical max(M, 0) for gamma=1.0 (no-mask control), gamma=0.2 (soft), and gamma=0.0 (hard)
    prevents negative calibrated scores from being raised by multiplication with gamma < 1.
    """
    pos = fused_maps.float().clamp_min(0.0)
    g = float(gamma)
    if g >= 1.0:
        return pos
    weight = g + (1.0 - g) * fg_masks_up.to(device=pos.device, dtype=torch.float32)
    return pos * weight


def audit_foreground_and_background_fps(
    *,
    labels: np.ndarray,
    gt_masks: np.ndarray,
    unmasked_pos_maps: np.ndarray | torch.Tensor,
    attenuated_maps: np.ndarray | torch.Tensor,
    fg_masks_up: np.ndarray | torch.Tensor,
    topk_pixels: int = 502,
    fg_threshold: float = 0.5,
) -> dict[str, float]:
    """Run all 3 Codex-mandated foreground/background FP & GT-region-loss audits.

    1. Normal hotspots in estimated background (pixel fraction & positive score mass in top-502).
    2. Worst-decile good images driven >50% by estimated background (+ worst-good index rank shift).
    3. GT anomaly pixels outside dilated mask AND exact count of connected GT regions entirely outside.
    """
    m_unm = unmasked_pos_maps.detach().cpu().numpy() if isinstance(unmasked_pos_maps, torch.Tensor) else np.asarray(unmasked_pos_maps)
    m_att = attenuated_maps.detach().cpu().numpy() if isinstance(attenuated_maps, torch.Tensor) else np.asarray(attenuated_maps)
    fg_arr = fg_masks_up.detach().cpu().numpy() if isinstance(fg_masks_up, torch.Tensor) else np.asarray(fg_masks_up)
    fg_bin = fg_arr >= fg_threshold
    bg_bin = ~fg_bin

    good_idx = np.flatnonzero(labels == 0)
    anom_idx = np.flatnonzero(labels == 1)

    # Audit 1 & 2: Good images top-k background hotspot fraction & score mass
    bg_pix_fracs = []
    bg_mass_fracs = []
    good_scores_unm = np.zeros(len(good_idx), dtype=np.float64)
    good_scores_att = np.zeros(len(good_idx), dtype=np.float64)
    for j, i in enumerate(good_idx):
        flat_s = m_unm[i].ravel()
        flat_bg = bg_bin[i].ravel()
        k = min(int(topk_pixels), flat_s.size)
        top_idx = np.argpartition(flat_s, -k)[-k:]
        top_vals = np.maximum(flat_s[top_idx], 0.0)
        top_bg = flat_bg[top_idx]
        bg_pix_fracs.append(float(top_bg.mean()))
        tot_mass = float(top_vals.sum())
        bg_mass_fracs.append(float(top_vals[top_bg].sum() / tot_mass) if tot_mass > 1e-12 else 0.0)
        good_scores_unm[j] = float(top_vals.mean())

        flat_att = m_att[i].ravel()
        good_scores_att[j] = float(np.partition(flat_att, -k)[-k:].mean())

    n_decile = max(1, int(math.ceil(0.10 * len(good_idx))))
    worst_decile_local = np.argsort(-good_scores_unm)[:n_decile]
    decile_bg_driven = sum(1 for j in worst_decile_local if bg_mass_fracs[j] > 0.50)

    # Track #1 worst good image before attenuation (e.g., GOOD #81 on pcb2)
    worst_local = int(worst_decile_local[0])
    worst_global_idx = int(good_idx[worst_local])
    # New rank of that image among good images after attenuation (1 = still worst)
    order_att = np.argsort(-good_scores_att)
    worst_new_rank = int(np.flatnonzero(order_att == worst_local)[0]) + 1

    # Audit 3: GT pixels outside dilated FG mask + connected GT regions ENTIRELY outside
    gt_b = np.asarray(gt_masks, dtype=bool)
    tot_gt_px = int(gt_b[anom_idx].sum())
    out_gt_px = int((gt_b[anom_idx] & bg_bin[anom_idx]).sum())

    total_regions = 0
    regions_entirely_outside = 0
    struct3 = np.ones((3, 3), dtype=bool)
    for i in anom_idx:
        if not gt_b[i].any():
            continue
        labeled, count = ndimage.label(gt_b[i], structure=struct3)
        total_regions += int(count)
        for rid in range(1, count + 1):
            rmask = (labeled == rid)
            if not (rmask & fg_bin[i]).any():
                regions_entirely_outside += 1

    return {
        "est_bg_area_pct": float(bg_bin[good_idx].mean() * 100.0),
        "good_top502_in_bg_pix_pct": float(np.mean(bg_pix_fracs) * 100.0),
        "good_top502_in_bg_mass_pct": float(np.mean(bg_mass_fracs) * 100.0),
        "worst_decile_count": float(n_decile),
        "worst_decile_bg_driven_count": float(decile_bg_driven),
        "worst_good_sample_idx": float(worst_global_idx),
        "worst_good_bg_mass_pct": float(bg_mass_fracs[worst_local] * 100.0),
        "worst_good_rank_after_att": float(worst_new_rank),
        "gt_px_outside_fg_pct": float(100.0 * out_gt_px / max(tot_gt_px, 1)),
        "gt_regions_total": float(total_regions),
        "gt_regions_entirely_outside": float(regions_entirely_outside),
    }
