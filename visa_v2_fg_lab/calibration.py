"""K-Means routing + Floor-Protected & Shift-Only Held-Out Conditional Tail Calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F


def quantize_rows_int8(mat: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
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
    """Deterministic INT8 K-Means router fitted strictly on `build/good` tokens."""

    def __init__(self, centers_q: np.ndarray, centers_sc: np.ndarray):
        self.centers_q = centers_q
        self.centers_sc = centers_sc
        self.num_clusters = int(centers_q.shape[0])
        self.dim = int(centers_q.shape[1])

    def deployed_bytes(self) -> int:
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
    ) -> "KMeansRouter":
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        n_patches = h_p * w_p
        rng = np.random.default_rng(seed)

        per_img = max(1, min(n_patches, math.ceil(max_samples / max(n_imgs, 1))))
        chunks = []
        for i in range(n_imgs):
            flat_i = np.asarray(tokens_4d[i], dtype=np.float32).reshape(n_patches, dim)
            if per_img < n_patches:
                pids = rng.choice(n_patches, per_img, replace=False)
                chunks.append(flat_i[pids])
            else:
                chunks.append(flat_i)
        samples = torch.as_tensor(np.concatenate(chunks, axis=0)[:max_samples], device=device, dtype=torch.float32)
        k = min(int(num_clusters), int(samples.shape[0]))

        gen = torch.Generator(device=device).manual_seed(seed)
        first = int(torch.randint(0, samples.shape[0], (1,), generator=gen, device=device).item())
        centers = torch.empty((k, dim), device=device, dtype=torch.float32)
        centers[0] = samples[first]
        min_d2 = (samples - centers[0]).square().sum(dim=-1)
        for c_i in range(1, k):
            probs = min_d2.clamp_min(0.0)
            p_sum = float(probs.sum().item())
            nxt = (
                int(torch.multinomial(probs / p_sum, 1, generator=gen).item())
                if p_sum > 1e-12
                else int(torch.randint(0, samples.shape[0], (1,), generator=gen, device=device).item())
            )
            centers[c_i] = samples[nxt]
            min_d2 = torch.minimum(min_d2, (samples - centers[c_i]).square().sum(dim=-1))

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
            centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)

        q, sc = quantize_rows_int8(centers)
        return cls(q, sc)

    def route_flat(
        self,
        tokens_flat: torch.Tensor,
        device: torch.device,
        *,
        top_m: int = 1,
        chunk_size: int = 8192,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
                w = torch.softmax(-(vals - vals[:, :1]), dim=1)
            idx_list.append(ids)
            w_list.append(w)
            d2_list.append(vals)
        return torch.cat(idx_list, dim=0), torch.cat(w_list, dim=0), torch.cat(d2_list, dim=0)

    def route_4d(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        image_batch: int = 16,
    ) -> torch.Tensor:
        """Return `(N, H_p, W_p)` int64 hard route ids on `device`."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        chunks = []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            ids, _, _ = self.route_flat(blk.reshape(-1, dim), device, top_m=1)
            chunks.append(ids[:, 0].reshape(bsz, h_p, w_p))
        return torch.cat(chunks, dim=0)


@dataclass
class BoundedCalibratorStats:
    """Per-route held-out calibration statistics with explicit floor diagnostics."""

    mode: str                         # upper95_unfloored | upper95_floored | upper95_shift
    num_routes: int
    q50: np.ndarray                   # (K,) float32
    q95: np.ndarray                   # (K,) float32
    raw_spread: np.ndarray            # (K,) float32 (q95_k - q50_k)
    eff_center: np.ndarray            # (K,) float32 subtracted center
    eff_spread: np.ndarray            # (K,) float32 denominator
    floor_hit: np.ndarray             # (K,) bool whether raw_spread < alpha * d_star
    route_counts: np.ndarray          # (K,) int64
    route_images: np.ndarray          # (K,) int32
    pooled_q50: float
    pooled_q95: float
    pooled_spread: float              # d_* = max(q95_pool - q50_pool, eps)
    floor_alpha: float

    def deployed_bytes(self) -> int:
        # Two FP16 tables (eff_center, eff_spread) of length K
        return int(2 * self.num_routes * 2)

    def summary_rows(self) -> list[dict]:
        rows = []
        for k in range(self.num_routes):
            rows.append({
                "route": k,
                "count": int(self.route_counts[k]),
                "images": int(self.route_images[k]),
                "q50": float(self.q50[k]),
                "q95": float(self.q95[k]),
                "raw_spread": float(self.raw_spread[k]),
                "eff_spread": float(self.eff_spread[k]),
                "floor_hit": int(self.floor_hit[k]),
                "d_star": float(self.pooled_spread),
            })
        return rows


class BoundedConditionalCalibrator:
    """Held-out normal conditional calibrator implementing all 3 Codex-specified modes:
      - `upper95_unfloored`: (e - q50_k) / max(q95_k - q50_k, eps)
      - `upper95_floored`:   (e - q50_k) / max(q95_k - q50_k, alpha * d_*)  [Codex primary: alpha=0.5]
      - `upper95_shift`:     (e - q95_k) / d_*                              [uniform slope, p95 anchored at 0]
    """

    def __init__(self, stats: BoundedCalibratorStats):
        self.stats = stats

    def deployed_bytes(self) -> int:
        return self.stats.deployed_bytes()

    @classmethod
    def fit(
        cls,
        scores_cal: np.ndarray,
        routes_cal: np.ndarray,
        *,
        num_routes: int,
        mode: str = "upper95_floored",
        floor_alpha: float = 0.5,
        min_images: int = 5,
        min_tokens: int = 64,
    ) -> "BoundedConditionalCalibrator":
        if mode not in ("upper95_unfloored", "upper95_floored", "upper95_shift"):
            raise ValueError(f"Unknown mode: {mode}")
        s = np.asarray(scores_cal, dtype=np.float64)
        r = np.asarray(routes_cal, dtype=np.int64)
        if s.shape != r.shape or s.ndim != 3:
            raise ValueError(f"Expected matching (N, H, W) arrays, got {s.shape} vs {r.shape}")
        n_imgs, h_p, w_p = s.shape
        s_flat = s.ravel()
        r_flat = r.ravel()
        img_ids_flat = np.repeat(np.arange(n_imgs, dtype=np.int32), h_p * w_p)

        p50, p95 = np.quantile(s_flat, [0.50, 0.95])
        d_star = float(max(p95 - p50, 1e-5))

        q50_arr = np.full(num_routes, p50, dtype=np.float32)
        q95_arr = np.full(num_routes, p95, dtype=np.float32)
        raw_sp_arr = np.full(num_routes, d_star, dtype=np.float32)
        eff_c = np.full(num_routes, p50, dtype=np.float32)
        eff_s = np.full(num_routes, d_star, dtype=np.float32)
        floor_hit = np.zeros(num_routes, dtype=bool)
        counts = np.zeros(num_routes, dtype=np.int64)
        img_counts = np.zeros(num_routes, dtype=np.int32)

        floor_val = float(max(floor_alpha * d_star, 1e-5))

        for k in range(num_routes):
            mk = (r_flat == k)
            cnt = int(mk.sum())
            counts[k] = cnt
            if cnt == 0:
                if mode == "upper95_shift":
                    eff_c[k] = float(p95)
                    eff_s[k] = d_star
                continue
            n_dist = int(np.unique(img_ids_flat[mk]).size)
            img_counts[k] = n_dist
            sk = s_flat[mk]
            k50, k95 = np.quantile(sk, [0.50, 0.95])
            k_sp = float(max(k95 - k50, 1e-5))

            # Empirical-Bayes shrinkage for sparse routes (tokens AND distinct cal images)
            if cnt < min_tokens or n_dist < min_images:
                w = (cnt / float(cnt + min_tokens)) * (n_dist / float(n_dist + min_images))
            else:
                w = 1.0
            b50 = float(w * k50 + (1.0 - w) * p50)
            b95 = float(w * k95 + (1.0 - w) * p95)
            bsp = float(max(w * k_sp + (1.0 - w) * d_star, 1e-5))

            q50_arr[k] = b50
            q95_arr[k] = b95
            raw_sp_arr[k] = bsp

            if mode == "upper95_unfloored":
                eff_c[k] = b50
                eff_s[k] = bsp
            elif mode == "upper95_floored":
                eff_c[k] = b50
                if bsp < floor_val:
                    floor_hit[k] = True
                    eff_s[k] = floor_val
                else:
                    eff_s[k] = bsp
            elif mode == "upper95_shift":
                eff_c[k] = b95
                eff_s[k] = d_star

        return cls(BoundedCalibratorStats(
            mode=mode,
            num_routes=num_routes,
            q50=q50_arr,
            q95=q95_arr,
            raw_spread=raw_sp_arr,
            eff_center=eff_c,
            eff_spread=eff_s,
            floor_hit=floor_hit,
            route_counts=counts,
            route_images=img_counts,
            pooled_q50=float(p50),
            pooled_q95=float(p95),
            pooled_spread=d_star,
            floor_alpha=float(floor_alpha),
        ))

    def transform(self, scores: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        device = scores.device
        c_t = torch.as_tensor(self.stats.eff_center, device=device, dtype=torch.float32)
        s_t = torch.as_tensor(self.stats.eff_spread, device=device, dtype=torch.float32).clamp_min(1e-5)
        r = routes.long()
        return (scores.float() - c_t[r]) / s_t[r]
