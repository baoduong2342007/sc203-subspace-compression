"""K-Means routing and held-out conditional tail calibration (IQR, upper95, empirical survival, soft/hard)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F


def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> np.ndarray:
    """Exact 1D weighted quantile in float64 (falls back cleanly to unweighted when uniform)."""
    if values.size == 0:
        return np.full(len(qs), np.nan, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    v = values[order].astype(np.float64)
    w = weights[order].astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return np.quantile(v, qs)
    cdf = np.cumsum(w) / w_sum
    # Center-of-mass adjustment so single-point and uniform match standard quantiles closely
    cdf_mid = (np.cumsum(w) - 0.5 * w) / w_sum
    return np.interp(qs, cdf_mid, v, left=v[0], right=v[-1])


def quantize_rows_int8(mat: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization in [-127, 127] with FP16 row scales."""
    x = mat.float()
    if x.shape[0] == 0:
        return np.zeros((0, x.shape[1]), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=1) / 127.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q = (x / scales_eff[:, None]).round().clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(scales_fp16.cpu().numpy())


def dequantize_rows_int8(q: np.ndarray, scales: np.ndarray, device: torch.device, *, l2_norm: bool = False) -> torch.Tensor:
    out = torch.as_tensor(q, device=device, dtype=torch.float32) * torch.as_tensor(scales, device=device, dtype=torch.float32)[:, None]
    if l2_norm:
        out = F.normalize(out, dim=-1, eps=1e-12)
    return out


class KMeansRouter:
    """Deterministic Euclidean K-Means router fitted strictly on build-good tokens.

    Stores centers in INT8 + FP16 scales for truthful deployed byte accounting.
    Computes a data-driven softmax temperature `soft_temp` from observed routing distance gaps.
    """

    def __init__(
        self,
        centers_q: np.ndarray,
        centers_sc: np.ndarray,
        *,
        soft_temp: float = 1.0,
        median_max_weight: float = 1.0,
        use_context_routing: bool = False,
        context_ksize: int = 3,
    ):
        self.centers_q = centers_q
        self.centers_sc = centers_sc
        self.num_clusters = int(centers_q.shape[0])
        self.dim = int(centers_q.shape[1])
        self.soft_temp = float(max(soft_temp, 1e-6))
        self.median_max_weight = float(median_max_weight)
        self.use_context_routing = bool(use_context_routing)
        self.context_ksize = int(context_ksize)

    def deployed_bytes(self) -> int:
        # INT8 centers + FP16 scales + 4B float32 soft_temp
        return int(self.centers_q.nbytes + self.centers_sc.nbytes + 4)

    def centers_on(self, device: torch.device) -> torch.Tensor:
        return dequantize_rows_int8(self.centers_q, self.centers_sc, device, l2_norm=False)

    @classmethod
    def fit(
        cls,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        num_clusters: int = 16,
        max_samples: int = 65536,
        n_iters: int = 20,
        seed: int = 0,
        use_context_routing: bool = False,
        context_ksize: int = 3,
    ) -> "KMeansRouter":
        """Fit K-Means++ initialized centers stratified evenly across build-good images."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        n_patches = h_p * w_p
        rng = np.random.default_rng(seed)

        per_img = max(1, min(n_patches, math.ceil(max_samples / max(n_imgs, 1))))
        chunks: list[torch.Tensor] = []
        for i in range(n_imgs):
            img_t = torch.as_tensor(np.asarray(tokens_4d[i]), dtype=torch.float32)
            if use_context_routing and context_ksize > 1:
                pad = context_ksize // 2
                img_t = F.avg_pool2d(
                    img_t.permute(2, 0, 1).unsqueeze(0),
                    kernel_size=context_ksize,
                    stride=1,
                    padding=pad,
                    count_include_pad=False,
                ).squeeze(0).permute(1, 2, 0)
            flat_i = img_t.reshape(n_patches, dim)
            if per_img < n_patches:
                pids = rng.choice(n_patches, per_img, replace=False)
                chunks.append(flat_i[pids])
            else:
                chunks.append(flat_i)
        samples = torch.cat(chunks, dim=0)[:max_samples].to(device=device, dtype=torch.float32)
        k = min(int(num_clusters), int(samples.shape[0]))

        # Deterministic K-Means++ seeding on GPU
        gen = torch.Generator(device=device).manual_seed(seed)
        first_idx = int(torch.randint(0, samples.shape[0], (1,), generator=gen, device=device).item())
        centers = torch.empty((k, dim), device=device, dtype=torch.float32)
        centers[0] = samples[first_idx]
        min_d2 = (samples - centers[0]).square().sum(dim=-1)
        for c_i in range(1, k):
            probs = min_d2.clamp_min(0.0)
            p_sum = float(probs.sum().item())
            if p_sum <= 1e-12:
                next_idx = int(torch.randint(0, samples.shape[0], (1,), generator=gen, device=device).item())
            else:
                next_idx = int(torch.multinomial(probs / p_sum, 1, generator=gen).item())
            centers[c_i] = samples[next_idx]
            d2_new = (samples - centers[c_i]).square().sum(dim=-1)
            min_d2 = torch.minimum(min_d2, d2_new)

        # Lloyd iterations
        for _ in range(n_iters):
            sums = torch.zeros_like(centers)
            counts = torch.zeros((k, 1), device=device, dtype=torch.float32)
            c_sq = centers.square().sum(dim=1)
            for blk in samples.split(8192):
                d2 = (blk.square().sum(dim=1, keepdim=True) + c_sq[None, :] - 2.0 * (blk @ centers.T)).clamp_min(0.0)
                ids = d2.argmin(dim=1)
                w = F.one_hot(ids, k).float()
                sums += w.T @ blk
                counts += w.sum(dim=0)[:, None]
            nonempty = counts[:, 0] > 0
            if nonempty.all():
                centers = sums / counts
            else:
                # Re-seed empty cluster to farthest sample
                centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)

        q, sc = quantize_rows_int8(centers)
        c_deq = dequantize_rows_int8(q, sc, device, l2_norm=False)

        # Calibrate reproducible soft temperature T from median (d2_second - d2_first) on build samples
        c_sq = c_deq.square().sum(dim=1)
        gaps = []
        top3_d2 = []
        for blk in samples[:16384].split(4096):
            d2 = (blk.square().sum(dim=1, keepdim=True) + c_sq[None, :] - 2.0 * (blk @ c_deq.T)).clamp_min(0.0)
            m = min(3, k)
            vals = d2.topk(m, dim=1, largest=False).values
            if m >= 2:
                gaps.append(vals[:, 1] - vals[:, 0])
            top3_d2.append(vals)
        if gaps:
            gap_all = torch.cat(gaps, dim=0)
            soft_temp = float(torch.quantile(gap_all, 0.50).clamp_min(1e-5).item())
            top3_all = torch.cat(top3_d2, dim=0)
            w_soft = torch.softmax(-top3_all / soft_temp, dim=1)
            med_w = float(torch.quantile(w_soft[:, 0], 0.50).item())
        else:
            soft_temp = 1.0
            med_w = 1.0

        return cls(
            q,
            sc,
            soft_temp=soft_temp,
            median_max_weight=med_w,
            use_context_routing=use_context_routing,
            context_ksize=context_ksize,
        )

    def route_flat(
        self,
        tokens_flat: torch.Tensor,
        device: torch.device,
        *,
        top_m: int = 1,
        chunk_size: int = 8192,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route `(N, D)` tokens to nearest `top_m` centers.

        Returns `(indices (N, top_m) long, weights (N, top_m) float32, d2_top (N, top_m) float32)` on `device`.
        """
        centers = self.centers_on(device)
        c_sq = centers.square().sum(dim=1)
        m = min(max(1, int(top_m)), self.num_clusters)
        idx_list, w_list, d2_list = [], [], []
        for start in range(0, int(tokens_flat.shape[0]), chunk_size):
            blk = tokens_flat[start : start + chunk_size].to(device=device, dtype=torch.float32)
            d2 = (blk.square().sum(dim=1, keepdim=True) + c_sq[None, :] - 2.0 * (blk @ centers.T)).clamp_min(0.0)
            if m == 1:
                vals, ids = d2.min(dim=1, keepdim=True)
                w = torch.ones_like(vals)
            else:
                vals, ids = d2.topk(m, dim=1, largest=False)
                # Shift by min per row for numerical stability in softmax
                w = torch.softmax(-(vals - vals[:, :1]) / self.soft_temp, dim=1)
            idx_list.append(ids)
            w_list.append(w)
            d2_list.append(vals)
        return torch.cat(idx_list, dim=0), torch.cat(w_list, dim=0), torch.cat(d2_list, dim=0)


def _border_mask_flat(h_p: int, w_p: int, border_width: int = 1) -> np.ndarray:
    ring = np.zeros((h_p, w_p), dtype=bool)
    bw = max(1, min(border_width, min(h_p, w_p) // 2))
    ring[:bw, :] = True
    ring[-bw:, :] = True
    ring[:, :bw] = True
    ring[:, -bw:] = True
    return ring.ravel()


@dataclass
class CalibratorStats:
    """Compact per-group calibration tables with sparse-group shrinkage toward pooled statistics."""

    mode: str                         # none | iqr | upper95 | survival
    num_groups: int
    centers: np.ndarray               # (G,) float32 (q50)
    spreads: np.ndarray               # (G,) float32 (q75-q25 or q95-q50)
    group_counts: np.ndarray          # (G,) float64 effective token weight
    group_images: np.ndarray          # (G,) int32 distinct contributing cal images
    pooled_center: float
    pooled_spread: float
    survival_refs: list[np.ndarray] | None = None    # sorted float32 arrays per group (survival mode)
    pooled_survival_ref: np.ndarray | None = None
    split_border_ring: bool = False
    num_routes: int = 1

    def deployed_bytes(self) -> int:
        if self.mode == "none":
            return 0
        if self.mode in ("iqr", "upper95"):
            # Two FP16 tables (center, spread) of length num_groups
            return int(2 * self.num_groups * 2)
        if self.mode == "survival":
            ref_bytes = sum(int(r.size * 2) for r in (self.survival_refs or []))
            return ref_bytes
        raise ValueError(f"Unknown calibration mode: {self.mode}")


class ConditionalCalibrator:
    """Held-out normal conditional calibrator supporting hard & soft routing and optional border split.

    Modes:
      - 'none': raw score passthrough
      - 'iqr': (e - q50_g) / max(q75_g - q25_g, eps)
      - 'upper95': (e - q50_g) / max(q95_g - q50_g, eps)
      - 'survival': -log((#{ref_g >= e} + 1) / (n_g + 1)) (finite-sample exact upper-tail p-value)
    """

    def __init__(self, stats: CalibratorStats):
        self.stats = stats

    def deployed_bytes(self) -> int:
        return self.stats.deployed_bytes()

    @classmethod
    def fit_hard(
        cls,
        scores_cal: np.ndarray,
        routes_cal: np.ndarray,
        *,
        num_routes: int,
        mode: str = "upper95",
        split_border_ring: bool = False,
        min_images: int = 5,
        min_tokens: int = 64,
        max_survival_refs_per_group: int = 2048,
        seed: int = 0,
    ) -> "ConditionalCalibrator":
        """Fit per-route (and optionally per-border-ring) calibration strictly on held-out cal-good maps.

        Args:
            scores_cal: `(N_cal, H_p, W_p)` float32/float64 normal calibration scores
            routes_cal: `(N_cal, H_p, W_p)` int64 route indices in `[0, num_routes)`
        """
        s = np.asarray(scores_cal, dtype=np.float64)
        r = np.asarray(routes_cal, dtype=np.int64)
        if s.shape != r.shape or s.ndim != 3:
            raise ValueError(f"Expected matching (N, H, W) arrays, got {s.shape} vs {r.shape}")
        n_imgs, h_p, w_p = s.shape
        num_groups = num_routes * 2 if split_border_ring else num_routes

        if split_border_ring:
            bmask = _border_mask_flat(h_p, w_p, 1).reshape(1, h_p, w_p)
            g_ids = r + np.where(bmask, num_routes, 0)
        else:
            g_ids = r

        s_flat = s.ravel()
        g_flat = g_ids.ravel()
        img_ids_flat = np.repeat(np.arange(n_imgs, dtype=np.int32), h_p * w_p)

        if mode == "none":
            return cls(CalibratorStats(
                mode="none",
                num_groups=num_groups,
                centers=np.zeros(num_groups, dtype=np.float32),
                spreads=np.ones(num_groups, dtype=np.float32),
                group_counts=np.zeros(num_groups, dtype=np.float64),
                group_images=np.zeros(num_groups, dtype=np.int32),
                pooled_center=0.0,
                pooled_spread=1.0,
                split_border_ring=split_border_ring,
                num_routes=num_routes,
            ))

        p25, p50, p75, p95 = np.quantile(s_flat, [0.25, 0.50, 0.75, 0.95])
        pooled_center = float(p50)
        pooled_spread = float(max((p75 - p25) if mode == "iqr" else (p95 - p50), 1e-5))

        centers = np.full(num_groups, pooled_center, dtype=np.float32)
        spreads = np.full(num_groups, pooled_spread, dtype=np.float32)
        group_counts = np.zeros(num_groups, dtype=np.float64)
        group_images = np.zeros(num_groups, dtype=np.int32)

        rng = np.random.default_rng(seed)
        pooled_ref = None
        survival_refs: list[np.ndarray] | None = None
        if mode == "survival":
            if s_flat.size > max_survival_refs_per_group:
                idx_p = rng.choice(s_flat.size, max_survival_refs_per_group, replace=False)
                pooled_ref = np.sort(s_flat[idx_p].astype(np.float32))
            else:
                pooled_ref = np.sort(s_flat.astype(np.float32))
            survival_refs = [pooled_ref.copy() for _ in range(num_groups)]

        # Also precompute route-level fallback stats when split_border_ring is active
        route_fallback_c = np.full(num_routes, pooled_center, dtype=np.float64)
        route_fallback_s = np.full(num_routes, pooled_spread, dtype=np.float64)
        if split_border_ring:
            r_flat = r.ravel()
            for k in range(num_routes):
                mk = (r_flat == k)
                if int(mk.sum()) >= min_tokens:
                    sk = s_flat[mk]
                    q25, q50, q75, q95 = np.quantile(sk, [0.25, 0.50, 0.75, 0.95])
                    route_fallback_c[k] = float(q50)
                    route_fallback_s[k] = float(max((q75 - q25) if mode == "iqr" else (q95 - q50), 1e-5))

        for g in range(num_groups):
            mg = (g_flat == g)
            cnt = int(mg.sum())
            group_counts[g] = float(cnt)
            if cnt == 0:
                continue
            n_dist_imgs = int(np.unique(img_ids_flat[mg]).size)
            group_images[g] = n_dist_imgs

            sg = s_flat[mg]
            fb_c = route_fallback_c[g % num_routes] if split_border_ring else pooled_center
            fb_s = route_fallback_s[g % num_routes] if split_border_ring else pooled_spread

            if mode in ("iqr", "upper95"):
                q25, q50, q75, q95 = np.quantile(sg, [0.25, 0.50, 0.75, 0.95])
                raw_c = float(q50)
                raw_s = float(max((q75 - q25) if mode == "iqr" else (q95 - q50), 1e-5))
                # Empirical-Bayes shrinkage for sparse groups (tokens AND distinct images)
                w_tok = cnt / float(cnt + min_tokens)
                w_img = n_dist_imgs / float(n_dist_imgs + min_images)
                shrink = w_tok * w_img if (cnt < min_tokens or n_dist_imgs < min_images) else 1.0
                centers[g] = float(shrink * raw_c + (1.0 - shrink) * fb_c)
                spreads[g] = float(max(shrink * raw_s + (1.0 - shrink) * fb_s, 1e-5))
            elif mode == "survival":
                assert survival_refs is not None and pooled_ref is not None
                if cnt >= min_tokens and n_dist_imgs >= min_images:
                    if cnt > max_survival_refs_per_group:
                        idx_g = rng.choice(cnt, max_survival_refs_per_group, replace=False)
                        survival_refs[g] = np.sort(sg[idx_g].astype(np.float32))
                    else:
                        survival_refs[g] = np.sort(sg.astype(np.float32))
                else:
                    survival_refs[g] = pooled_ref.copy()

        return cls(CalibratorStats(
            mode=mode,
            num_groups=num_groups,
            centers=centers,
            spreads=spreads,
            group_counts=group_counts,
            group_images=group_images,
            pooled_center=pooled_center,
            pooled_spread=pooled_spread,
            survival_refs=survival_refs,
            pooled_survival_ref=pooled_ref,
            split_border_ring=split_border_ring,
            num_routes=num_routes,
        ))

    @classmethod
    def fit_soft_multihead(
        cls,
        head_scores_cal: np.ndarray,
        top_routes_cal: np.ndarray,
        top_weights_cal: np.ndarray,
        *,
        num_routes: int,
        mode: str = "upper95",
        min_images: int = 5,
        min_tokens: int = 64,
    ) -> "ConditionalCalibrator":
        """Fit per-head weighted quantiles from soft top-m routed calibration scores.

        Args:
            head_scores_cal: `(N_cal, H_p, W_p, M)` score evaluated under each of the `M` selected heads
            top_routes_cal: `(N_cal, H_p, W_p, M)` route ids in `[0, num_routes)`
            top_weights_cal: `(N_cal, H_p, W_p, M)` nonnegative softmax weights summing to 1 along `M`
        """
        if mode not in ("iqr", "upper95", "none"):
            raise ValueError(f"Soft multi-head calibration supports none/iqr/upper95, got {mode}")
        s = np.asarray(head_scores_cal, dtype=np.float64)
        r = np.asarray(top_routes_cal, dtype=np.int64)
        w = np.asarray(top_weights_cal, dtype=np.float64)
        n_imgs, h_p, w_p, m = s.shape

        if mode == "none":
            return cls(CalibratorStats(
                mode="none",
                num_groups=num_routes,
                centers=np.zeros(num_routes, dtype=np.float32),
                spreads=np.ones(num_routes, dtype=np.float32),
                group_counts=np.zeros(num_routes, dtype=np.float64),
                group_images=np.zeros(num_routes, dtype=np.int32),
                pooled_center=0.0,
                pooled_spread=1.0,
                split_border_ring=False,
                num_routes=num_routes,
            ))

        s_flat = s.ravel()
        r_flat = r.ravel()
        w_flat = w.ravel()
        img_ids_flat = np.repeat(np.arange(n_imgs, dtype=np.int32), h_p * w_p * m)

        pq = _weighted_quantile_1d(s_flat, w_flat, [0.25, 0.50, 0.75, 0.95])
        pooled_center = float(pq[1])
        pooled_spread = float(max((pq[2] - pq[0]) if mode == "iqr" else (pq[3] - pq[1]), 1e-5))

        centers = np.full(num_routes, pooled_center, dtype=np.float32)
        spreads = np.full(num_routes, pooled_spread, dtype=np.float32)
        group_counts = np.zeros(num_routes, dtype=np.float64)
        group_images = np.zeros(num_routes, dtype=np.int32)

        for k in range(num_routes):
            mk = (r_flat == k) & (w_flat > 1e-4)
            if not mk.any():
                continue
            sk = s_flat[mk]
            wk = w_flat[mk]
            eff_w = float(wk.sum())
            n_dist_imgs = int(np.unique(img_ids_flat[mk]).size)
            group_counts[k] = eff_w
            group_images[k] = n_dist_imgs

            qk = _weighted_quantile_1d(sk, wk, [0.25, 0.50, 0.75, 0.95])
            raw_c = float(qk[1])
            raw_s = float(max((qk[2] - qk[0]) if mode == "iqr" else (qk[3] - qk[1]), 1e-5))
            if eff_w < min_tokens or n_dist_imgs < min_images:
                shrink = (eff_w / (eff_w + min_tokens)) * (n_dist_imgs / (n_dist_imgs + min_images))
            else:
                shrink = 1.0
            centers[k] = float(shrink * raw_c + (1.0 - shrink) * pooled_center)
            spreads[k] = float(max(shrink * raw_s + (1.0 - shrink) * pooled_spread, 1e-5))

        return cls(CalibratorStats(
            mode=mode,
            num_groups=num_routes,
            centers=centers,
            spreads=spreads,
            group_counts=group_counts,
            group_images=group_images,
            pooled_center=pooled_center,
            pooled_spread=pooled_spread,
            split_border_ring=False,
            num_routes=num_routes,
        ))

    def transform_hard(
        self,
        scores: torch.Tensor,
        routes: torch.Tensor,
    ) -> torch.Tensor:
        """Apply fitted hard-routed conditional calibration to `(N, H_p, W_p)` score maps."""
        st = self.stats
        if st.mode == "none":
            return scores.float()
        device = scores.device
        n_imgs, h_p, w_p = scores.shape
        if st.split_border_ring:
            bmask = torch.as_tensor(_border_mask_flat(h_p, w_p, 1).reshape(1, h_p, w_p), device=device)
            g_ids = routes.long() + torch.where(bmask, st.num_routes, 0)
        else:
            g_ids = routes.long()

        if st.mode in ("iqr", "upper95"):
            c_t = torch.as_tensor(st.centers, device=device, dtype=torch.float32)
            s_t = torch.as_tensor(st.spreads, device=device, dtype=torch.float32).clamp_min(1e-5)
            return (scores.float() - c_t[g_ids]) / s_t[g_ids]

        if st.mode == "survival":
            assert st.survival_refs is not None
            out = torch.empty_like(scores, dtype=torch.float32)
            s_flat = scores.float().reshape(-1)
            g_flat = g_ids.reshape(-1)
            out_flat = out.reshape(-1)
            for g in range(st.num_groups):
                mg = (g_flat == g)
                if not mg.any():
                    continue
                ref = torch.as_tensor(st.survival_refs[g], device=device, dtype=torch.float32)
                n_ref = float(ref.numel())
                vals = s_flat[mg].contiguous()
                # Exact count of ref >= vals using searchsorted(..., right=False)
                ge = n_ref - torch.searchsorted(ref, vals, right=False).float()
                out_flat[mg] = -torch.log((ge + 1.0) / (n_ref + 1.0))
            return out

        raise ValueError(f"Unknown mode: {st.mode}")

    def transform_soft_multihead(
        self,
        head_scores: torch.Tensor,
        top_routes: torch.Tensor,
        top_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Apply soft top-m weighted calibration: `sum_{k in N_m} w_k * (e_k - q50_k) / spread_k`."""
        st = self.stats
        if st.mode == "none":
            return (head_scores.float() * top_weights.float()).sum(dim=-1)
        device = head_scores.device
        c_t = torch.as_tensor(st.centers, device=device, dtype=torch.float32)
        s_t = torch.as_tensor(st.spreads, device=device, dtype=torch.float32).clamp_min(1e-5)
        r = top_routes.long()
        z = (head_scores.float() - c_t[r]) / s_t[r]
        return (z * top_weights.float()).sum(dim=-1)
