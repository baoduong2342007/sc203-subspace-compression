"""Compact INT8 Appearance Routers and Shrinkage-Reanchored Conditional Calibrator (Direction 1).

Implements:
- Deterministic INT8 routers: `coords64_int8` (primary, 0 B projection), `full768_int8`, `dct32_int8`.
- Exact image-balanced weighted quantiles (and token-pooled control) with right-continuous tie handling.
- Smooth image-count shrinkage (`w_k = n_k / (n_k + m0)`), floor protection (`alpha * d_*`),
  re-anchoring to pooled residual units, conservative blending (`eta`), and explicit identity fallback.
- Full clean ablation ladder (`A0_raw` -> `A5_primary`) + `shift_only` control.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F

VALID_ROUTER_TYPES = ("coords64_int8", "full768_int8", "dct32_int8")
VALID_CAL_MODES = (
    "A0_raw",
    "A1_unfloored_z",
    "A2_floored_z",
    "A3_reanchored_noshrink",
    "A4_reanchored_shrink_eta1",
    "A5_primary",
    "shift_only",
)
VALID_QUANTILE_MODES = ("image_balanced", "token_pooled")
VALID_SHRINKAGE_MODES = ("image_only", "joint_image_token")


def _splitmix64_next(state: int) -> tuple[int, int]:
    """Pure-Python deterministic 64-bit SplitMix64 PRNG step (platform & NumPy-version invariant)."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def deterministic_coord_indices(dim: int, router_dim: int, coord_seed: int = 20301) -> np.ndarray:
    """Deterministic sorted coordinate indices via SplitMix64 Fisher-Yates (zero serialized projection bytes)."""
    d = int(dim)
    r = min(d, max(1, int(router_dim)))
    if r == d:
        return np.arange(d, dtype=np.int64)
    pool = list(range(d))
    state = (int(coord_seed) ^ (d * 0x517CC1B727220A95)) & 0xFFFFFFFFFFFFFFFF
    chosen = []
    for i in range(r):
        state, rnd = _splitmix64_next(state)
        j = i + (rnd % (d - i))
        pool[i], pool[j] = pool[j], pool[i]
        chosen.append(pool[i])
    chosen.sort()
    return np.asarray(chosen, dtype=np.int64)


def dct2_prefix_matrix(dim: int, out_dim: int, *, device: torch.device | None = None) -> torch.Tensor:
    """First `out_dim` orthonormal DCT-II basis rows of shape `(out_dim, dim)` (analytic, 0 B stored)."""
    n = int(dim)
    m = min(n, max(1, int(out_dim)))
    k = torch.arange(m, device=device, dtype=torch.float64)[:, None]
    j = torch.arange(n, device=device, dtype=torch.float64)[None, :]
    mat = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * n))
    mat[0] *= math.sqrt(1.0 / n)
    if m > 1:
        mat[1:] *= math.sqrt(2.0 / n)
    return mat.float()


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


def dequantize_rows_int8(q: np.ndarray, scales: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.as_tensor(q, device=device, dtype=torch.float32)
        * torch.as_tensor(scales, device=device, dtype=torch.float32)[:, None]
    )


def project_router_tokens(
    tokens_2d: torch.Tensor,
    *,
    router_type: str,
    router_dim: int,
    coord_seed: int,
    coord_idx_t: torch.Tensor | None = None,
    dct_mat_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project raw B+ patch tokens `(M, D)` to router descriptor `(M, d_r)` with NO token normalization."""
    if router_type == "full768_int8":
        return tokens_2d.float()
    if router_type == "coords64_int8":
        if coord_idx_t is None:
            idx = deterministic_coord_indices(int(tokens_2d.shape[1]), router_dim, coord_seed)
            coord_idx_t = torch.as_tensor(idx, device=tokens_2d.device, dtype=torch.long)
        return tokens_2d.float().index_select(1, coord_idx_t)
    if router_type == "dct32_int8":
        if dct_mat_t is None:
            dct_mat_t = dct2_prefix_matrix(int(tokens_2d.shape[1]), router_dim, device=tokens_2d.device)
        return tokens_2d.float() @ dct_mat_t.T
    raise ValueError(f"Unknown router_type: {router_type}")


@dataclass
class CompactINT8Router:
    """Deployed INT8 appearance router using identical quantized centers for calibration and inference."""

    router_type: str
    input_dim: int
    router_dim: int
    coord_seed: int
    centers_q: np.ndarray     # (K, d_r) int8
    centers_sc: np.ndarray    # (K,) float16

    @property
    def num_routes(self) -> int:
        return int(self.centers_q.shape[0])

    def payload_bytes(self) -> int:
        return int(self.centers_q.nbytes + self.centers_sc.nbytes)

    def prepare_gpu(self, device: torch.device) -> dict:
        """Dequantize centers and precompute analytic projection tensors once per class load."""
        centers = dequantize_rows_int8(self.centers_q, self.centers_sc, device)
        c_sq = centers.square().sum(dim=1)
        coord_idx_t = None
        dct_mat_t = None
        if self.router_type == "coords64_int8":
            idx = deterministic_coord_indices(self.input_dim, self.router_dim, self.coord_seed)
            coord_idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
        elif self.router_type == "dct32_int8":
            dct_mat_t = dct2_prefix_matrix(self.input_dim, self.router_dim, device=device)
        return {
            "router_type": self.router_type,
            "router_dim": self.router_dim,
            "coord_seed": self.coord_seed,
            "centers": centers,
            "c_sq": c_sq,
            "coord_idx_t": coord_idx_t,
            "dct_mat_t": dct_mat_t,
            "num_routes": self.num_routes,
        }

    @staticmethod
    def route_flat_prepared(
        tokens_2d: torch.Tensor,
        prepared: dict,
        *,
        chunk_size: int = 16384,
    ) -> torch.Tensor:
        """Hard nearest-center assignment using deployed dequantized INT8 centers."""
        centers = prepared["centers"]
        if int(centers.shape[0]) == 1:
            return torch.zeros(int(tokens_2d.shape[0]), device=centers.device, dtype=torch.long)
        c_sq = prepared["c_sq"]
        out = []
        for start in range(0, int(tokens_2d.shape[0]), chunk_size):
            blk = tokens_2d[start : start + chunk_size].to(device=centers.device, dtype=torch.float32)
            proj = project_router_tokens(
                blk,
                router_type=prepared["router_type"],
                router_dim=prepared["router_dim"],
                coord_seed=prepared["coord_seed"],
                coord_idx_t=prepared["coord_idx_t"],
                dct_mat_t=prepared["dct_mat_t"],
            )
            d2 = (proj.square().sum(dim=1, keepdim=True) + c_sq[None, :] - 2.0 * (proj @ centers.T)).clamp_min(0.0)
            out.append(d2.argmin(dim=1))
        return torch.cat(out, dim=0)

    def route_tokens_3d(
        self,
        tokens_3d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        image_batch: int = 32,
        prepared: dict | None = None,
    ) -> torch.Tensor:
        """Assign route ids `(N, H_p, W_p)` on `device` from `(N, P, D)` token tensor."""
        n_imgs, n_patches, dim = [int(s) for s in tokens_3d.shape]
        side_p = int(round(math.sqrt(n_patches)))
        if side_p * side_p != n_patches:
            raise ValueError(f"Expected square patch grid, got {n_patches}")
        prep = prepared if prepared is not None else self.prepare_gpu(device)
        chunks = []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_3d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            rids = self.route_flat_prepared(blk.reshape(-1, dim), prep)
            chunks.append(rids.reshape(bsz, side_p, side_p))
        return torch.cat(chunks, dim=0)

    @classmethod
    def fit(
        cls,
        build_tokens_3d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        router_type: str = "coords64_int8",
        num_routes: int = 16,
        router_dim: int | None = None,
        coord_seed: int = 20301,
        router_seed: int = 0,
        max_samples: int = 65536,
        n_iters: int = 20,
    ) -> "CompactINT8Router":
        """Fit deterministic K-Means++ router on image-balanced `build/good` tokens, then quantize INT8."""
        if router_type not in VALID_ROUTER_TYPES:
            raise ValueError(f"Unknown router_type: {router_type}")
        n_imgs, n_patches, dim = [int(s) for s in build_tokens_3d.shape]
        if router_dim is None:
            if router_type == "coords64_int8":
                r_dim = min(64, dim)
            elif router_type == "dct32_int8":
                r_dim = min(32, dim)
            else:
                r_dim = dim
        else:
            r_dim = min(int(router_dim), dim)

        # Image-balanced sampling on build/good
        rng = np.random.default_rng(int(router_seed))
        per_img = max(1, min(n_patches, math.ceil(int(max_samples) / max(n_imgs, 1))))
        chunks = []
        for i in range(n_imgs):
            arr = np.asarray(build_tokens_3d[i], dtype=np.float32)  # (P, D)
            if per_img < n_patches:
                pids = rng.choice(n_patches, size=per_img, replace=False)
                chunks.append(arr[pids])
            else:
                chunks.append(arr)
        raw_samples = np.concatenate(chunks, axis=0)[:max_samples]

        samp_t = torch.as_tensor(raw_samples, device=device, dtype=torch.float32)
        proj = project_router_tokens(
            samp_t,
            router_type=router_type,
            router_dim=r_dim,
            coord_seed=coord_seed,
        )
        n_samp, d_eff = int(proj.shape[0]), int(proj.shape[1])
        k = min(max(1, int(num_routes)), n_samp)

        if k == 1:
            centers = proj.mean(dim=0, keepdim=True)
        else:
            # Deterministic K-Means++ initialization on CPU generator mapped cleanly to device
            gen = torch.Generator(device=device).manual_seed(int(router_seed))
            first = int(torch.randint(0, n_samp, (1,), generator=gen, device=device).item())
            centers = torch.empty((k, d_eff), device=device, dtype=torch.float32)
            centers[0] = proj[first]
            min_d2 = (proj - centers[0]).square().sum(dim=-1)
            for c_i in range(1, k):
                probs = min_d2.clamp_min(0.0)
                p_sum = float(probs.sum().item())
                if p_sum > 1e-12:
                    nxt = int(torch.multinomial(probs / p_sum, 1, generator=gen).item())
                else:
                    nxt = int(torch.randint(0, n_samp, (1,), generator=gen, device=device).item())
                centers[c_i] = proj[nxt]
                min_d2 = torch.minimum(min_d2, (proj - centers[c_i]).square().sum(dim=-1))

            for _ in range(int(n_iters)):
                sums = torch.zeros_like(centers)
                counts = torch.zeros((k, 1), device=device, dtype=torch.float32)
                c_sq = centers.square().sum(dim=1)
                for blk in proj.split(8192):
                    d2 = (blk.square().sum(dim=1, keepdim=True) + c_sq[None, :] - 2.0 * (blk @ centers.T)).clamp_min(0.0)
                    ids = d2.argmin(dim=1)
                    w = F.one_hot(ids, k).float()
                    sums += w.T @ blk
                    counts += w.sum(dim=0)[:, None]
                centers = torch.where(counts > 0, sums / counts.clamp_min(1.0), centers)

        q, sc = quantize_rows_int8(centers)
        return cls(
            router_type=router_type,
            input_dim=dim,
            router_dim=d_eff,
            coord_seed=int(coord_seed),
            centers_q=q,
            centers_sc=sc,
        )


def weighted_quantiles_1d(
    values: np.ndarray,
    weights: np.ndarray,
    probs: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Exact right-continuous weighted empirical quantile `inf { t : F_hat(t) >= p }`.

    Aggregates weights across identical tied values so tie handling is strictly exact.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if v.size == 0 or v.size != w.size:
        raise ValueError("values and weights must be nonempty with matching lengths")
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        raise ValueError("weights must have positive sum")

    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order] / w_sum

    # Collapse ties cleanly so F_hat(t) is right-continuous at each unique value
    unique_v, first_idx = np.unique(v_s, return_index=True)
    if unique_v.size == v_s.size:
        cdf = np.cumsum(w_s)
    else:
        w_uniq = np.add.reduceat(w_s, first_idx)
        cdf = np.cumsum(w_uniq)
    cdf[-1] = 1.0

    out = []
    for p in probs:
        p_clamped = min(max(float(p), 0.0), 1.0)
        idx = int(np.searchsorted(cdf, p_clamped, side="left"))
        idx = min(idx, unique_v.size - 1)
        out.append(float(unique_v[idx]))
    return np.asarray(out, dtype=np.float64)


@dataclass
class CalibratorConfig:
    """Complete specification for Shrinkage-Reanchored Conditional Calibration & ablations."""

    cal_mode: str = "A5_primary"
    quantile_mode: str = "image_balanced"
    q_hi: float = 0.95
    shrinkage_mode: str = "image_only"
    shrinkage_m0: float = 10.0
    shrinkage_c0: float = 64.0
    floor_alpha: float = 0.5
    blend_eta: float = 0.5
    min_support_images: int = 3
    eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unknown cal_mode: {self.cal_mode}")
        if self.quantile_mode not in VALID_QUANTILE_MODES:
            raise ValueError(f"Unknown quantile_mode: {self.quantile_mode}")
        if self.shrinkage_mode not in VALID_SHRINKAGE_MODES:
            raise ValueError(f"Unknown shrinkage_mode: {self.shrinkage_mode}")


@dataclass
class ScaleCalibratorParams:
    """Deployed per-scale affine calibration table `e' = slope_a[k] * e + intercept_b[k]` + audit stats."""

    config: CalibratorConfig
    num_routes: int
    slope_a: np.ndarray             # (K,) float32
    intercept_b: np.ndarray         # (K,) float32
    supported: np.ndarray           # (K,) uint8 (1=calibrated, 0=fallback)
    pooled_b: float
    pooled_d: float
    degenerate_pooled: bool
    route_images: np.ndarray        # (K,) int32
    route_tokens: np.ndarray        # (K,) int64
    route_b_raw: np.ndarray         # (K,) float32
    route_d_raw: np.ndarray         # (K,) float32
    route_b_shrunk: np.ndarray      # (K,) float32
    route_d_shrunk: np.ndarray      # (K,) float32
    route_shrink_w: np.ndarray      # (K,) float32
    floor_hit: np.ndarray           # (K,) uint8
    cal_fallback_token_frac: float

    def payload_bytes(self) -> int:
        # Fixed deployed layout: slope_a (K*4B) + intercept_b (K*4B) + supported_mask (ceil(K/8) B)
        return int(self.slope_a.nbytes + self.intercept_b.nbytes + math.ceil(self.num_routes / 8.0))

    def pack_supported_bits(self) -> np.ndarray:
        n_bytes = int(math.ceil(self.num_routes / 8.0))
        packed = np.zeros(n_bytes, dtype=np.uint8)
        for k in range(self.num_routes):
            if int(self.supported[k]) != 0:
                packed[k // 8] |= (1 << (k % 8))
        return packed

    @staticmethod
    def unpack_supported_bits(packed: np.ndarray, num_routes: int) -> np.ndarray:
        out = np.zeros(num_routes, dtype=np.uint8)
        for k in range(num_routes):
            out[k] = 1 if (int(packed[k // 8]) & (1 << (k % 8))) else 0
        return out

    def diagnostics_dict(self) -> dict:
        return {
            "cal_mode": self.config.cal_mode,
            "num_routes": self.num_routes,
            "pooled_b": self.pooled_b,
            "pooled_d": self.pooled_d,
            "degenerate_pooled": int(self.degenerate_pooled),
            "supported_routes": int(self.supported.sum()),
            "floor_hit_routes": int(self.floor_hit.sum()),
            "cal_fallback_token_frac": float(self.cal_fallback_token_frac),
            "mean_shrink_w": float(self.route_shrink_w[self.route_images > 0].mean()) if (self.route_images > 0).any() else 0.0,
            "min_route_images": int(self.route_images.min()) if self.num_routes > 0 else 0,
            "max_route_images": int(self.route_images.max()) if self.num_routes > 0 else 0,
        }


def fit_scale_calibrator(
    scores_cal: np.ndarray | torch.Tensor,
    routes_cal: np.ndarray | torch.Tensor,
    *,
    num_routes: int,
    config: CalibratorConfig,
) -> ScaleCalibratorParams:
    """Fit per-scale conditional calibration strictly on held-out `calibration/good` deployed scores."""
    s = scores_cal.detach().cpu().numpy().astype(np.float64) if isinstance(scores_cal, torch.Tensor) else np.asarray(scores_cal, dtype=np.float64)
    r = routes_cal.detach().cpu().numpy().astype(np.int64) if isinstance(routes_cal, torch.Tensor) else np.asarray(routes_cal, dtype=np.int64)
    if s.shape != r.shape or s.ndim != 3:
        raise ValueError(f"Expected matching (N, H_p, W_p) arrays, got {s.shape} vs {r.shape}")

    n_imgs, h_p, w_p = s.shape
    n_patches = h_p * w_p
    k_num = int(num_routes)
    s_flat = s.reshape(n_imgs, n_patches)
    r_flat = r.reshape(n_imgs, n_patches)

    # Pooled distribution (same estimator rule as per-route!)
    pooled_vals = s_flat.ravel()
    if config.quantile_mode == "image_balanced":
        pooled_w = np.full(pooled_vals.size, 1.0 / max(pooled_vals.size, 1), dtype=np.float64)
    else:
        pooled_w = np.ones(pooled_vals.size, dtype=np.float64)
    b_star, qhi_star = weighted_quantiles_1d(pooled_vals, pooled_w, (0.50, config.q_hi))
    d_star = float(max(qhi_star - b_star, 0.0))
    eps = float(config.eps)
    degenerate_pooled = bool(d_star <= eps)

    slope_a = np.ones(k_num, dtype=np.float32)
    intercept_b = np.zeros(k_num, dtype=np.float32)
    supported = np.zeros(k_num, dtype=np.uint8)
    route_images = np.zeros(k_num, dtype=np.int32)
    route_tokens = np.zeros(k_num, dtype=np.int64)
    route_b_raw = np.full(k_num, b_star, dtype=np.float32)
    route_d_raw = np.full(k_num, d_star, dtype=np.float32)
    route_b_shrunk = np.full(k_num, b_star, dtype=np.float32)
    route_d_shrunk = np.full(k_num, d_star, dtype=np.float32)
    route_shrink_w = np.zeros(k_num, dtype=np.float32)
    floor_hit = np.zeros(k_num, dtype=np.uint8)

    mode = config.cal_mode
    eta_eff = float(config.blend_eta)
    if mode in ("A1_unfloored_z", "A2_floored_z", "A3_reanchored_noshrink", "A4_reanchored_shrink_eta1"):
        eta_eff = 1.0
    elif mode == "A0_raw":
        eta_eff = 0.0

    # Determine per-route statistics
    fallback_tokens = 0
    total_tokens = int(s.size)

    for k in range(k_num):
        # Collect per-image tokens routed to k
        vals_list = []
        weights_list = []
        n_k = 0
        c_k = 0
        for i in range(n_imgs):
            mk = (r_flat[i] == k)
            cik = int(mk.sum())
            if cik > 0:
                n_k += 1
                c_k += cik
                vals_list.append(s_flat[i][mk])
                if config.quantile_mode == "image_balanced":
                    weights_list.append(np.full(cik, 1.0 / float(cik), dtype=np.float64))
                else:
                    weights_list.append(np.ones(cik, dtype=np.float64))

        route_images[k] = n_k
        route_tokens[k] = c_k

        # Explicit identity branch when eta==0, A0_raw, degenerate pooled spread, or insufficient image support
        if mode == "A0_raw" or eta_eff == 0.0 or degenerate_pooled or n_k < int(config.min_support_images):
            fallback_tokens += c_k
            if mode in ("A1_unfloored_z", "A2_floored_z") and (not degenerate_pooled) and eta_eff != 0.0:
                # Codex rule: for z-score rows A1-A2, unsupported routes use pooled standardized units
                inv_d = 1.0 / max(d_star, eps)
                slope_a[k] = np.float32(inv_d)
                intercept_b[k] = np.float32(-b_star * inv_d)
            else:
                slope_a[k] = np.float32(1.0)
                intercept_b[k] = np.float32(0.0)
            continue

        supported[k] = 1
        vk = np.concatenate(vals_list, axis=0)
        wk = np.concatenate(weights_list, axis=0)
        b_k, qhi_k = weighted_quantiles_1d(vk, wk, (0.50, config.q_hi))
        d_k = float(max(qhi_k - b_k, 0.0))
        route_b_raw[k] = np.float32(b_k)
        route_d_raw[k] = np.float32(d_k)

        # Shrinkage weight
        use_shrink = mode in ("A4_reanchored_shrink_eta1", "A5_primary", "shift_only")
        if use_shrink:
            w_img = float(n_k) / float(n_k + max(float(config.shrinkage_m0), 0.0))
            if config.shrinkage_mode == "joint_image_token":
                w_tok = float(c_k) / float(c_k + max(float(config.shrinkage_c0), 0.0))
                w_k = w_img * w_tok
            else:
                w_k = w_img
        else:
            w_k = 1.0

        b_tilde = (1.0 - w_k) * b_star + w_k * b_k
        d_tilde = (1.0 - w_k) * d_star + w_k * d_k
        route_b_shrunk[k] = np.float32(b_tilde)
        route_d_shrunk[k] = np.float32(d_tilde)
        route_shrink_w[k] = np.float32(w_k)

        if mode == "A1_unfloored_z":
            denom = max(d_tilde, eps)
            slope_a[k] = np.float32(1.0 / denom)
            intercept_b[k] = np.float32(-b_tilde / denom)
        elif mode == "A2_floored_z":
            floor_v = float(config.floor_alpha) * d_star
            if d_tilde < floor_v:
                floor_hit[k] = 1
            denom = max(d_tilde, floor_v, eps)
            slope_a[k] = np.float32(1.0 / denom)
            intercept_b[k] = np.float32(-b_tilde / denom)
        elif mode in ("A3_reanchored_noshrink", "A4_reanchored_shrink_eta1", "A5_primary"):
            floor_v = float(config.floor_alpha) * d_star
            if d_tilde < floor_v:
                floor_hit[k] = 1
            denom = max(d_tilde, floor_v, eps)
            # e_cond = b_* + (d_* / denom) * (e - b_tilde)
            # e' = (1 - eta) * e + eta * e_cond
            g = d_star / denom
            a_k = (1.0 - eta_eff) + eta_eff * g
            beta_k = eta_eff * (b_star - g * b_tilde)
            slope_a[k] = np.float32(a_k)
            intercept_b[k] = np.float32(beta_k)
        elif mode == "shift_only":
            # h_k = b_tilde + d_tilde; h_* = b_* + d_*; e_cond = e + h_* - h_k
            # e' = e + eta * (h_* - h_k)
            h_k = b_tilde + d_tilde
            h_star = b_star + d_star
            slope_a[k] = np.float32(1.0)
            intercept_b[k] = np.float32(eta_eff * (h_star - h_k))
        else:
            raise ValueError(f"Unhandled cal_mode: {mode}")

    return ScaleCalibratorParams(
        config=config,
        num_routes=k_num,
        slope_a=slope_a,
        intercept_b=intercept_b,
        supported=supported,
        pooled_b=float(b_star),
        pooled_d=float(d_star),
        degenerate_pooled=degenerate_pooled,
        route_images=route_images,
        route_tokens=route_tokens,
        route_b_raw=route_b_raw,
        route_d_raw=route_d_raw,
        route_b_shrunk=route_b_shrunk,
        route_d_shrunk=route_d_shrunk,
        route_shrink_w=route_shrink_w,
        floor_hit=floor_hit,
        cal_fallback_token_frac=float(fallback_tokens) / float(max(total_tokens, 1)),
    )


def apply_scale_calibrator(
    raw_maps: torch.Tensor,
    routes: torch.Tensor,
    slope_a: torch.Tensor,
    intercept_b: torch.Tensor,
    *,
    supported: torch.Tensor | None = None,
    bypass_identity: bool = False,
) -> tuple[torch.Tensor, float]:
    """Apply deployed per-route affine calibration `a[r] * e + b[r]` on GPU/CPU.

    Returns `(calibrated_maps, test_fallback_token_frac)`.
    When `bypass_identity=True`, returns exact bit-identical `raw_maps`.
    """
    if bypass_identity:
        return raw_maps, 1.0
    r = routes.long()
    out = raw_maps.float() * slope_a[r] + intercept_b[r]
    if supported is not None:
        fb_frac = float((supported[r] == 0).float().mean().item())
    else:
        fb_frac = 0.0
    return out, fb_frac
