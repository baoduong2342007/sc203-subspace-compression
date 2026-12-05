"""Upgraded VisA-ready training-free detectors:
1. GlobalPCADetector (SC203 B+ exact baseline + whitened / relative / parallel-energy options)
2. LocalMixturePCADetector (Routed Adaptive Local PCA with orthogonal + parallel scoring & soft/hard routing)
3. StratifiedCoresetKNNDetector (Stratified 64D-projected farthest-first coreset, INT8 bank, exact chunked 1-NN/3-NN)
4. Intra-image self-reference scoring (late secondary ablation excluding local window)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F

from .calibration import KMeansRouter, dequantize_rows_int8, quantize_rows_int8


def quantize_int8_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column INT8 quantization in [-127, 127] with FP16 column scales."""
    x = matrix.float()
    if x.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.int8), np.zeros((0,), dtype=np.float16)
    scales_f32 = (x.abs().amax(dim=0) / 127.0).clamp_min(1e-7)
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp_min(1e-7)
    q = (x / scales_eff[None, :]).round().clamp(-127, 127).to(torch.int8)
    return np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(scales_fp16.cpu().numpy())


def dequantize_int8_columns(q: np.ndarray, scales: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(q, device=device, dtype=torch.float32) * torch.as_tensor(scales, device=device, dtype=torch.float32)[None, :]


@dataclass
class PCASpectrum:
    """Exact two-pass Float64 PCA spectrum."""

    mu: torch.Tensor       # (D,) float32 CPU
    evals: torch.Tensor    # (D,) float64 descending >= 0 CPU
    evecs: torch.Tensor    # (D, D) float32 CPU
    r95: int
    r99: int
    dim: int
    n_tokens: int


def fit_pca_spectrum_streaming(
    tokens_4d: np.ndarray | torch.Tensor,
    device: torch.device,
    *,
    image_batch: int = 16,
) -> PCASpectrum:
    """Exact two-pass Float64 PCA directly over `(N, H_p, W_p, D)` memmap without loading all images into RAM."""
    n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
    total_tokens = n_imgs * h_p * w_p
    if total_tokens < 2:
        raise ValueError("PCA requires at least 2 tokens")

    mu = torch.zeros(dim, dtype=torch.float64, device=device)
    for start in range(0, n_imgs, image_batch):
        chunk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float64)
        mu += chunk.reshape(-1, dim).sum(dim=0)
    mu /= float(total_tokens)

    cov = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    for start in range(0, n_imgs, image_batch):
        chunk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float64)
        centered = chunk.reshape(-1, dim) - mu
        cov += centered.T @ centered
    cov /= float(max(total_tokens - 1, 1))
    cov = 0.5 * (cov + cov.T)

    return _spectrum_from_mu_cov(mu, cov, total_tokens)


def _spectrum_from_mu_cov(mu: torch.Tensor, cov: torch.Tensor, total_tokens: int) -> PCASpectrum:
    dim = int(mu.numel())
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]

    total_var = evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(evals, dim=0) / total_var
    r95 = min(max(1, int(torch.searchsorted(cum, torch.tensor(0.95, dtype=torch.float64, device=evals.device)).item()) + 1), dim)
    r99 = min(max(1, int(torch.searchsorted(cum, torch.tensor(0.99, dtype=torch.float64, device=evals.device)).item()) + 1), dim)
    return PCASpectrum(
        mu=mu.float().cpu().contiguous(),
        evals=evals.cpu().contiguous(),
        evecs=evecs.float().cpu().contiguous(),
        r95=r95,
        r99=r99,
        dim=dim,
        n_tokens=int(total_tokens),
    )


@dataclass
class EncodedSubspaceHead:
    """Compact INT8-quantized adaptive PCA head (top or minor) with load-time QR."""

    side: str                       # "top" | "minor"
    mu_fp16: np.ndarray             # (D,) float16
    basis_q: np.ndarray             # (D, m) int8
    basis_sc: np.ndarray            # (m,) float16
    minor_evals_fp16: np.ndarray | None   # (m,) float16 when side == "minor" (optional for whitening)
    dim: int
    m: int
    r95: int
    r99: int
    n_tokens: int
    n_images: int

    def deployed_bytes(self, *, include_evals: bool = False) -> int:
        total = int(self.mu_fp16.nbytes + self.basis_q.nbytes + self.basis_sc.nbytes + 16)
        if include_evals and self.minor_evals_fp16 is not None:
            total += int(self.minor_evals_fp16.nbytes)
        return total

    def load_gpu(self, device: torch.device, *, use_qr: bool = True) -> dict:
        mu = torch.as_tensor(self.mu_fp16, device=device, dtype=torch.float32)
        if self.m == 0:
            q_mat = torch.zeros((self.dim, 0), device=device, dtype=torch.float32)
        else:
            u_hat = dequantize_int8_columns(self.basis_q, self.basis_sc, device)
            if use_qr:
                q_mat, _ = torch.linalg.qr(u_hat, mode="reduced")
            else:
                q_mat = u_hat
        minor_ev = (
            torch.as_tensor(self.minor_evals_fp16, device=device, dtype=torch.float32)
            if self.minor_evals_fp16 is not None
            else None
        )
        return {"mu": mu, "Q": q_mat, "side": self.side, "m": self.m, "minor_evals": minor_ev}


def encode_adaptive_head(
    spectrum: PCASpectrum,
    *,
    ev_threshold: float = 0.99,
    side_mode: str = "adaptive",
    r_max: int | None = None,
    n_images: int = 0,
) -> EncodedSubspaceHead:
    """Encode a PCASpectrum into an INT8 adaptive (`top` or `minor`) head."""
    dim = spectrum.dim
    total_var = spectrum.evals.sum().clamp_min(1e-12)
    cum = torch.cumsum(spectrum.evals, dim=0) / total_var
    k_top = min(max(1, int(torch.searchsorted(cum, torch.tensor(ev_threshold, dtype=torch.float64)).item()) + 1), dim)
    k_minor = dim - k_top

    if side_mode == "top":
        chosen = "top"
    elif side_mode == "minor":
        chosen = "minor"
    elif side_mode == "adaptive":
        chosen = "top" if k_top <= k_minor else "minor"
    else:
        raise ValueError(f"Unknown side_mode: {side_mode}")

    if chosen == "top":
        m = min(k_top, r_max) if r_max is not None else k_top
        u = spectrum.evecs[:, :m].contiguous()
        minor_ev = None
    else:
        m = min(k_minor, r_max) if r_max is not None else k_minor
        u = spectrum.evecs[:, dim - m : dim].contiguous() if m > 0 else torch.zeros((dim, 0), dtype=torch.float32)
        minor_ev = spectrum.evals[dim - m : dim].numpy().astype(np.float16) if m > 0 else np.zeros((0,), dtype=np.float16)

    q, sc = quantize_int8_columns(u)
    return EncodedSubspaceHead(
        side=chosen,
        mu_fp16=np.ascontiguousarray(spectrum.mu.numpy().astype(np.float16)),
        basis_q=q,
        basis_sc=sc,
        minor_evals_fp16=minor_ev,
        dim=dim,
        m=m,
        r95=spectrum.r95,
        r99=spectrum.r99,
        n_tokens=spectrum.n_tokens,
        n_images=int(n_images),
    )


def score_tokens_with_loaded_head(
    x_flat: torch.Tensor,
    loaded: dict,
    *,
    score_mode: str = "plain",      # plain | whitened | relative
    whiten_rho: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `(e_orth, e_para)` for `(N, D)` float32 tokens on GPU without catastrophic cancellation."""
    u = x_flat - loaded["mu"]
    q_mat = loaded["Q"]
    side = loaded["side"]
    m = loaded["m"]

    total = u.square().sum(dim=-1)
    if side == "top":
        if m == 0:
            e_orth = total
            e_para = torch.zeros_like(total)
        else:
            proj = u @ q_mat
            resid = u - (proj @ q_mat.T)
            e_orth = resid.square().sum(dim=-1)
            e_para = proj.square().sum(dim=-1)
        if score_mode == "relative":
            e_orth = e_orth / total.clamp_min(1e-8)
        elif score_mode == "whitened":
            # Whitened minor requires minor eigenvalues; for top-stored head fall back to plain
            pass
    elif side == "minor":
        if m == 0:
            e_orth = torch.zeros_like(total)
            e_para = total
        else:
            a = u @ q_mat
            e_orth_plain = a.square().sum(dim=-1)
            # Cancellation-free parallel energy: ||u - (u Q_minor) Q_minor^T||^2
            para_vec = u - (a @ q_mat.T)
            e_para = para_vec.square().sum(dim=-1)
            if score_mode == "plain":
                e_orth = e_orth_plain
            elif score_mode == "relative":
                e_orth = e_orth_plain / total.clamp_min(1e-8)
            elif score_mode == "whitened":
                lam = loaded["minor_evals"]
                if lam is None or lam.numel() != m:
                    raise ValueError("Whitened minor scoring requires minor_evals")
                v = ((1.0 - whiten_rho) * lam + whiten_rho * lam.mean()).clamp_min(1e-8)
                e_orth = (a.square() / v[None, :]).sum(dim=-1)
            else:
                raise ValueError(f"Unknown score_mode: {score_mode}")
    else:
        raise ValueError(f"Unknown side: {side}")
    return e_orth, e_para


class GlobalPCADetector:
    """Single-scale global adaptive-INT8 PCA detector (exact SC203 B+ baseline + ablations)."""

    def __init__(self, head: EncodedSubspaceHead):
        self.head = head

    def deployed_bytes(self, *, include_evals: bool = False) -> int:
        return self.head.deployed_bytes(include_evals=include_evals)

    @classmethod
    def fit(
        cls,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        ev_threshold: float = 0.99,
        side_mode: str = "adaptive",
        r_max: int | None = None,
    ) -> "GlobalPCADetector":
        spec = fit_pca_spectrum_streaming(tokens_4d, device)
        head = encode_adaptive_head(
            spec,
            ev_threshold=ev_threshold,
            side_mode=side_mode,
            r_max=r_max,
            n_images=int(tokens_4d.shape[0]),
        )
        return cls(head)

    def score_4d(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        score_mode: str = "plain",
        whiten_rho: float = 0.10,
        image_batch: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(orth_maps, para_maps)` of shape `(N, H_p, W_p)` float32 on `device`."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        loaded = self.head.load_gpu(device, use_qr=True)
        orth_chunks, para_chunks = [], []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            eo, ep = score_tokens_with_loaded_head(
                blk.reshape(-1, dim), loaded, score_mode=score_mode, whiten_rho=whiten_rho
            )
            orth_chunks.append(eo.reshape(bsz, h_p, w_p))
            para_chunks.append(ep.reshape(bsz, h_p, w_p))
        return torch.cat(orth_chunks, dim=0), torch.cat(para_chunks, dim=0)


class LocalMixturePCADetector:
    """Routed Adaptive Mixture of Local PCA Subspaces with sparse-cluster global fallback.

    Supports both hard routing (score winning head) and soft top-m routing (score all m selected heads!).
    """

    def __init__(
        self,
        router: KMeansRouter,
        global_head: EncodedSubspaceHead,
        local_heads: list[EncodedSubspaceHead | None],
    ):
        self.router = router
        self.global_head = global_head
        self.local_heads = local_heads  # None entries fall back to global_head

    def deployed_bytes(self, *, include_evals: bool = False) -> int:
        total = self.router.deployed_bytes()
        any_fallback = any(h is None for h in self.local_heads)
        if any_fallback:
            total += self.global_head.deployed_bytes(include_evals=include_evals)
        for h in self.local_heads:
            if h is not None:
                total += h.deployed_bytes(include_evals=include_evals)
        return total

    def head_summary(self) -> list[dict]:
        rows = []
        for k, h in enumerate(self.local_heads):
            if h is None:
                rows.append({"route": k, "fallback": 1, "side": self.global_head.side, "m": self.global_head.m, "r95": self.global_head.r95, "r99": self.global_head.r99, "n_tokens": 0, "n_images": 0})
            else:
                rows.append({"route": k, "fallback": 0, "side": h.side, "m": h.m, "r95": h.r95, "r99": h.r99, "n_tokens": h.n_tokens, "n_images": h.n_images})
        return rows

    @classmethod
    def fit(
        cls,
        tokens_4d: np.ndarray | torch.Tensor,
        router: KMeansRouter,
        global_head: EncodedSubspaceHead,
        device: torch.device,
        *,
        ev_threshold: float = 0.99,
        side_mode: str = "adaptive",
        r_max: int | None = None,
        min_images: int = 8,
        min_tokens: int = 256,
        image_batch: int = 16,
    ) -> "LocalMixturePCADetector":
        """Two-pass streaming Float64 local covariance per cluster (RAM-safe on Colab T4/L4)."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        k_num = router.num_clusters
        n_patches = h_p * w_p

        # Pass 1: per-cluster sums, counts, and distinct image counts
        sums = torch.zeros((k_num, dim), dtype=torch.float64, device=device)
        counts = np.zeros(k_num, dtype=np.int64)
        img_counts = np.zeros(k_num, dtype=np.int64)

        def _route_batch(blk_4d: torch.Tensor) -> torch.Tensor:
            if router.use_context_routing and router.context_ksize > 1:
                pad = router.context_ksize // 2
                ctx = F.avg_pool2d(
                    blk_4d.permute(0, 3, 1, 2),
                    kernel_size=router.context_ksize,
                    stride=1,
                    padding=pad,
                    count_include_pad=False,
                ).permute(0, 2, 3, 1)
                r_in = ctx.reshape(-1, dim)
            else:
                r_in = blk_4d.reshape(-1, dim)
            ids, _, _ = router.route_flat(r_in, device, top_m=1)
            return ids[:, 0]

        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            ids = _route_batch(blk)
            flat64 = blk.reshape(-1, dim).double()
            ids_img = ids.reshape(bsz, n_patches)
            for k in range(k_num):
                mk = (ids == k)
                cnt = int(mk.sum().item())
                if cnt > 0:
                    sums[k] += flat64[mk].sum(dim=0)
                    counts[k] += cnt
                    img_counts[k] += int((ids_img == k).any(dim=1).sum().item())

        active = [k for k in range(k_num) if counts[k] >= min_tokens and img_counts[k] >= min_images]
        mus = torch.zeros((k_num, dim), dtype=torch.float64, device=device)
        for k in active:
            mus[k] = sums[k] / float(counts[k])

        # Pass 2: accumulate Float64 covariances for active clusters on CPU to cap GPU VRAM!
        covs = {k: torch.zeros((dim, dim), dtype=torch.float64, device=device) for k in active}
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            ids = _route_batch(blk)
            flat64 = blk.reshape(-1, dim).double()
            for k in active:
                mk = (ids == k)
                if mk.any():
                    centered = flat64[mk] - mus[k]
                    covs[k] += centered.T @ centered

        local_heads: list[EncodedSubspaceHead | None] = [None] * k_num
        for k in active:
            cov = covs[k] / float(max(counts[k] - 1, 1))
            cov = 0.5 * (cov + cov.T)
            spec_k = _spectrum_from_mu_cov(mus[k], cov, int(counts[k]))
            local_heads[k] = encode_adaptive_head(
                spec_k,
                ev_threshold=ev_threshold,
                side_mode=side_mode,
                r_max=r_max,
                n_images=int(img_counts[k]),
            )
        return cls(router, global_head, local_heads)

    def _load_all_heads(self, device: torch.device) -> tuple[dict, list[dict]]:
        g_loaded = self.global_head.load_gpu(device, use_qr=True)
        loaded_list = [
            (h.load_gpu(device, use_qr=True) if h is not None else g_loaded)
            for h in self.local_heads
        ]
        return g_loaded, loaded_list

    def route_4d(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        top_m: int = 1,
        image_batch: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(routes, weights)` of shape `(N, H_p, W_p, top_m)` on `device`."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        r_chunks, w_chunks = [], []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            if self.router.use_context_routing and self.router.context_ksize > 1:
                pad = self.router.context_ksize // 2
                r_in = F.avg_pool2d(
                    blk.permute(0, 3, 1, 2),
                    kernel_size=self.router.context_ksize,
                    stride=1,
                    padding=pad,
                    count_include_pad=False,
                ).permute(0, 2, 3, 1).reshape(-1, dim)
            else:
                r_in = blk.reshape(-1, dim)
            ids, w, _ = self.router.route_flat(r_in, device, top_m=top_m)
            m = int(ids.shape[1])
            r_chunks.append(ids.reshape(bsz, h_p, w_p, m))
            w_chunks.append(w.reshape(bsz, h_p, w_p, m))
        return torch.cat(r_chunks, dim=0), torch.cat(w_chunks, dim=0)

    def score_4d_hard(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        score_mode: str = "plain",
        whiten_rho: float = 0.10,
        image_batch: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hard-routed scoring returning `(orth_maps, para_maps, route_maps)` of shape `(N, H_p, W_p)`."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        _, loaded_heads = self._load_all_heads(device)
        k_num = len(loaded_heads)
        orth_chunks, para_chunks, route_chunks = [], [], []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            flat = blk.reshape(-1, dim)
            if self.router.use_context_routing and self.router.context_ksize > 1:
                pad = self.router.context_ksize // 2
                r_in = F.avg_pool2d(
                    blk.permute(0, 3, 1, 2),
                    kernel_size=self.router.context_ksize,
                    stride=1,
                    padding=pad,
                    count_include_pad=False,
                ).permute(0, 2, 3, 1).reshape(-1, dim)
            else:
                r_in = flat
            ids, _, _ = self.router.route_flat(r_in, device, top_m=1)
            ids_1d = ids[:, 0]
            eo = torch.empty(flat.shape[0], device=device, dtype=torch.float32)
            ep = torch.empty(flat.shape[0], device=device, dtype=torch.float32)
            for k in range(k_num):
                mk = (ids_1d == k)
                if mk.any():
                    ko, kp = score_tokens_with_loaded_head(
                        flat[mk], loaded_heads[k], score_mode=score_mode, whiten_rho=whiten_rho
                    )
                    eo[mk] = ko
                    ep[mk] = kp
            orth_chunks.append(eo.reshape(bsz, h_p, w_p))
            para_chunks.append(ep.reshape(bsz, h_p, w_p))
            route_chunks.append(ids_1d.reshape(bsz, h_p, w_p))
        return torch.cat(orth_chunks, dim=0), torch.cat(para_chunks, dim=0), torch.cat(route_chunks, dim=0)

    def score_4d_soft_multihead(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        top_m: int = 3,
        score_mode: str = "plain",
        whiten_rho: float = 0.10,
        image_batch: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ALL `top_m` selected local heads per patch.

        Returns `(orth_m, para_m, routes_m, weights_m)` each of shape `(N, H_p, W_p, top_m)`.
        """
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        _, loaded_heads = self._load_all_heads(device)
        k_num = len(loaded_heads)
        m_eff = min(max(1, int(top_m)), k_num)

        orth_chunks, para_chunks, r_chunks, w_chunks = [], [], [], []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            flat = blk.reshape(-1, dim)
            if self.router.use_context_routing and self.router.context_ksize > 1:
                pad = self.router.context_ksize // 2
                r_in = F.avg_pool2d(
                    blk.permute(0, 3, 1, 2),
                    kernel_size=self.router.context_ksize,
                    stride=1,
                    padding=pad,
                    count_include_pad=False,
                ).permute(0, 2, 3, 1).reshape(-1, dim)
            else:
                r_in = flat
            ids, weights, _ = self.router.route_flat(r_in, device, top_m=m_eff)
            eo = torch.empty((flat.shape[0], m_eff), device=device, dtype=torch.float32)
            ep = torch.empty((flat.shape[0], m_eff), device=device, dtype=torch.float32)
            for slot in range(m_eff):
                slot_ids = ids[:, slot]
                for k in range(k_num):
                    mk = (slot_ids == k)
                    if mk.any():
                        ko, kp = score_tokens_with_loaded_head(
                            flat[mk], loaded_heads[k], score_mode=score_mode, whiten_rho=whiten_rho
                        )
                        eo[mk, slot] = ko
                        ep[mk, slot] = kp
            orth_chunks.append(eo.reshape(bsz, h_p, w_p, m_eff))
            para_chunks.append(ep.reshape(bsz, h_p, w_p, m_eff))
            r_chunks.append(ids.reshape(bsz, h_p, w_p, m_eff))
            w_chunks.append(weights.reshape(bsz, h_p, w_p, m_eff))
        return (
            torch.cat(orth_chunks, dim=0),
            torch.cat(para_chunks, dim=0),
            torch.cat(r_chunks, dim=0),
            torch.cat(w_chunks, dim=0),
        )


def _normalized_grid_coords(h_p: int, w_p: int) -> np.ndarray:
    """Return `(h_p * w_p, 2)` float32 normalized coordinates `(y, x)` in `[0, 1]^2`."""
    ys = np.linspace(0.0, 1.0, h_p, dtype=np.float32) if h_p > 1 else np.zeros(1, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, w_p, dtype=np.float32) if w_p > 1 else np.zeros(1, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.ravel(), xx.ravel()], axis=1)


def _pool_image_tokens(img_3d: torch.Tensor, pool_ksize: int) -> torch.Tensor:
    """Apply valid-neighbor `avg_pool2d(pool_ksize)` to a single `(H_p, W_p, D)` image tensor."""
    if pool_ksize <= 1:
        return img_3d
    pad = pool_ksize // 2
    return F.avg_pool2d(
        img_3d.permute(2, 0, 1).unsqueeze(0),
        kernel_size=pool_ksize,
        stride=1,
        padding=pad,
        count_include_pad=False,
    ).squeeze(0).permute(1, 2, 0).contiguous()


class StratifiedCoresetKNNDetector:
    """INT8-quantized greedy coreset bank with stratified route+spatial candidates, optional 3x3 pooling,
    optional normalized spatial coordinates for position-aware PCB retrieval S_lambda(z, p), and exact chunked kNN.

    Selection order is preserved so slicing `[:M_sub]` yields an exact nested smaller budget (e.g., 4096 inside 16384).
    """

    def __init__(
        self,
        bank_q: np.ndarray,
        bank_sc: np.ndarray,
        *,
        coords_fp16: np.ndarray | None = None,
        pool_ksize: int = 1,
    ):
        self.bank_q = bank_q          # (M, D) int8
        self.bank_sc = bank_sc        # (M,) float16
        self.coords_fp16 = coords_fp16  # (M, 2) float16 normalized [0, 1]^2
        self.pool_ksize = int(pool_ksize)
        self.size = int(bank_q.shape[0])
        self.dim = int(bank_q.shape[1])

    def deployed_bytes(self, m_limit: int | None = None, *, include_coords: bool = False) -> int:
        m = self.size if m_limit is None else min(self.size, int(m_limit))
        extra = (m * 4) if (include_coords and self.coords_fp16 is not None) else 0
        return int(m * self.dim + m * 2 + extra + 16)

    @classmethod
    def fit(
        cls,
        tokens_4d: np.ndarray | torch.Tensor,
        router: KMeansRouter | None,
        device: torch.device,
        *,
        coreset_size: int = 4096,
        max_candidates: int = 65536,
        proj_dim: int = 64,
        pool_ksize: int = 1,
        spatial_weight_in_select: float = 0.0,
        seed: int = 0,
    ) -> "StratifiedCoresetKNNDetector":
        """Build stratified candidate pool across images, routes & coarse 4x4 spatial cells,
        then run 64D-projected farthest-first greedy selection."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        n_patches = h_p * w_p
        rng = np.random.default_rng(seed)
        grid_coords = _normalized_grid_coords(h_p, w_p)  # (N_patches, 2)

        # Coarse 4x4 spatial cell id per patch to protect spatial coverage for PCB position-aware retrieval
        cy = np.minimum((grid_coords[:, 0] * 4).astype(np.int64), 3)
        cx = np.minimum((grid_coords[:, 1] * 4).astype(np.int64), 3)
        cell_ids = cy * 4 + cx  # 0..15

        per_img_budget = max(1, min(n_patches, math.ceil(max_candidates / max(n_imgs, 1))))
        cand_chunks: list[np.ndarray] = []
        coord_chunks: list[np.ndarray] = []

        for i in range(n_imgs):
            img_3d = torch.as_tensor(np.asarray(tokens_4d[i]), dtype=torch.float32)
            if pool_ksize > 1:
                img_3d = _pool_image_tokens(img_3d, pool_ksize)
            img_t = img_3d.reshape(n_patches, dim)
            if per_img_budget >= n_patches:
                cand_chunks.append(img_t.half().numpy())
                coord_chunks.append(grid_coords)
                continue

            used_mask = np.zeros(n_patches, dtype=bool)
            chosen_idx: list[int] = []
            # 1) Guarantee at least 1 token from each of the 16 coarse spatial cells
            for cid in range(16):
                c_locs = np.flatnonzero(cell_ids == cid)
                if c_locs.size > 0 and len(chosen_idx) < per_img_budget:
                    pick = int(rng.choice(c_locs))
                    chosen_idx.append(pick)
                    used_mask[pick] = True
            # 2) Guarantee tokens from every occupied K-Means route (protects rare tips/components!)
            if router is not None and len(chosen_idx) < per_img_budget:
                ids_t, _, _ = router.route_flat(img_t, device, top_m=1)
                ids_np = ids_t[:, 0].cpu().numpy()
                occ = np.unique(ids_np)
                rem_for_routes = per_img_budget - len(chosen_idx)
                base_per_route = max(1, min(2, rem_for_routes // max(len(occ), 1)))
                for r_id in occ:
                    r_locs = np.flatnonzero((ids_np == r_id) & (~used_mask))
                    if r_locs.size > 0:
                        take = min(base_per_route, r_locs.size)
                        picks = rng.choice(r_locs, take, replace=False)
                        chosen_idx.extend(picks.tolist())
                        used_mask[picks] = True
            # 3) Fill remaining budget randomly
            rem = per_img_budget - len(chosen_idx)
            if rem > 0:
                avail = np.flatnonzero(~used_mask)
                if avail.size > 0:
                    extra = rng.choice(avail, min(rem, avail.size), replace=False)
                    chosen_idx.extend(extra.tolist())
            sel = np.asarray(chosen_idx[:per_img_budget], dtype=np.int64)
            cand_chunks.append(img_t[sel].half().numpy())
            coord_chunks.append(grid_coords[sel])

        cand_np = np.concatenate(cand_chunks, axis=0)
        coord_np = np.concatenate(coord_chunks, axis=0)
        if cand_np.shape[0] > max_candidates:
            keep = rng.choice(cand_np.shape[0], max_candidates, replace=False)
            cand_np = cand_np[keep]
            coord_np = coord_np[keep]

        # Unit-normalize candidates for cosine-distance geometry
        cand_gpu = F.normalize(torch.as_tensor(cand_np, device=device, dtype=torch.float32), dim=-1, eps=1e-12)
        coord_gpu = torch.as_tensor(coord_np, device=device, dtype=torch.float32)
        n_cand = int(cand_gpu.shape[0])
        m_target = min(int(coreset_size), n_cand)

        # Fixed seeded 64D random projection (+ optional spatial coords so coreset preserves identical parts at distinct PCB sites!)
        gen = torch.Generator(device=device).manual_seed(seed)
        proj_mat = torch.randn((dim, min(proj_dim, dim)), generator=gen, device=device, dtype=torch.float32)
        proj_mat /= math.sqrt(float(proj_mat.shape[1]))
        cand_proj = cand_gpu @ proj_mat  # (N_cand, 64)
        if spatial_weight_in_select > 0.0:
            cand_proj = torch.cat([cand_proj, math.sqrt(spatial_weight_in_select) * coord_gpu], dim=1)

        selected = np.empty(m_target, dtype=np.int64)
        first = int(torch.randint(0, n_cand, (1,), generator=gen, device=device).item())
        selected[0] = first
        min_d2 = (cand_proj - cand_proj[first]).square().sum(dim=-1)
        min_d2[first] = -1.0

        for step in range(1, m_target):
            nxt = int(torch.argmax(min_d2).item())
            selected[step] = nxt
            d2_new = (cand_proj - cand_proj[nxt]).square().sum(dim=-1)
            min_d2 = torch.minimum(min_d2, d2_new)
            min_d2[nxt] = -1.0

        sel_t = torch.as_tensor(selected, device=device, dtype=torch.long)
        chosen_full = cand_gpu[sel_t]
        bank_q, bank_sc = quantize_rows_int8(chosen_full)
        chosen_coords = np.ascontiguousarray(coord_np[selected].astype(np.float16))
        return cls(bank_q, bank_sc, coords_fp16=chosen_coords, pool_ksize=pool_ksize)

    def score_4d(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        k_neighbors: tuple[int, ...] = (1, 3),
        m_limit: int | None = None,
        spatial_lambda: float = 0.0,
        query_chunk: int = 4096,
        bank_chunk: int = 4096,
        image_batch: int = 8,
    ) -> dict[int, torch.Tensor]:
        """Exact chunked kNN search supporting appearance-only (lambda=0) or position-aware S_lambda(z, p).

        S_lambda(z, p) = ||z - b_j||^2 + lambda * ||p - p_j||^2, where p, p_j in [0, 1]^2.
        """
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        m_eff = self.size if m_limit is None else min(self.size, int(m_limit))
        k_max = min(max(k_neighbors), m_eff)
        bank = dequantize_rows_int8(self.bank_q[:m_eff], self.bank_sc[:m_eff], device, l2_norm=True)

        use_spatial = float(spatial_lambda) > 0.0
        if use_spatial:
            if self.coords_fp16 is None:
                raise ValueError("spatial_lambda > 0 requires coords_fp16 stored in coreset bank")
            bank_coords = torch.as_tensor(self.coords_fp16[:m_eff], device=device, dtype=torch.float32)
            bank_c_sq = bank_coords.square().sum(dim=1)
            img_coords_1 = torch.as_tensor(_normalized_grid_coords(h_p, w_p), device=device, dtype=torch.float32)
        else:
            bank_coords = bank_c_sq = img_coords_1 = None

        out_lists: dict[int, list[torch.Tensor]] = {k: [] for k in k_neighbors}
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            if self.pool_ksize > 1:
                pad = self.pool_ksize // 2
                blk = F.avg_pool2d(
                    blk.permute(0, 3, 1, 2),
                    kernel_size=self.pool_ksize,
                    stride=1,
                    padding=pad,
                    count_include_pad=False,
                ).permute(0, 2, 3, 1).contiguous()
            q_all = F.normalize(blk.reshape(-1, dim), dim=-1, eps=1e-12)
            q_coords_all = img_coords_1.repeat(bsz, 1) if use_spatial and img_coords_1 is not None else None
            n_q = int(q_all.shape[0])
            top_d2_chunks = []
            for qs in range(0, n_q, query_chunk):
                q = q_all[qs : qs + query_chunk]
                qc = q_coords_all[qs : qs + query_chunk] if q_coords_all is not None else None
                running_best: torch.Tensor | None = None
                for bs in range(0, m_eff, bank_chunk):
                    b = bank[bs : bs + bank_chunk]
                    d2 = (2.0 - 2.0 * (q @ b.T)).clamp_min(0.0)
                    if use_spatial and qc is not None and bank_coords is not None and bank_c_sq is not None:
                        bc = bank_coords[bs : bs + bank_chunk]
                        bc_sq = bank_c_sq[bs : bs + bank_chunk]
                        sp_d2 = (qc.square().sum(dim=1, keepdim=True) + bc_sq[None, :] - 2.0 * (qc @ bc.T)).clamp_min(0.0)
                        d2 = d2 + float(spatial_lambda) * sp_d2
                    k_loc = min(k_max, int(b.shape[0]))
                    loc_best = d2.topk(k_loc, dim=1, largest=False).values
                    if running_best is None:
                        running_best = loc_best
                    else:
                        merged = torch.cat([running_best, loc_best], dim=1)
                        running_best = merged.topk(min(k_max, int(merged.shape[1])), dim=1, largest=False).values
                assert running_best is not None
                top_d2_chunks.append(running_best)
            top_d2 = torch.cat(top_d2_chunks, dim=0)
            for k in k_neighbors:
                k_c = min(int(k), int(top_d2.shape[1]))
                out_lists[k].append(top_d2[:, :k_c].mean(dim=1).reshape(bsz, h_p, w_p))
        return {k: torch.cat(v, dim=0) for k, v in out_lists.items()}


def score_intra_image_self_reference(
    tokens_4d: np.ndarray | torch.Tensor,
    device: torch.device,
    *,
    exclude_radius: int = 2,
    k_neighbors: int = 3,
) -> torch.Tensor:
    """Compute intra-image kNN cosine distance excluding each patch's `(2r+1)x(2r+1)` local window.

    Intended strictly as a late secondary ablation head on repeated-instance VisA classes
    (e.g., macaroni1/2, candle, capsules).
    """
    n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
    n_patches = h_p * w_p
    ys = torch.arange(h_p, device=device).repeat_interleave(w_p)
    xs = torch.arange(w_p, device=device).repeat(h_p)
    # Exclude local Chebyshev window max(|dy|, |dx|) <= exclude_radius
    excl_mask = (torch.abs(ys[:, None] - ys[None, :]) <= exclude_radius) & (
        torch.abs(xs[:, None] - xs[None, :]) <= exclude_radius
    )
    k_eff = min(max(1, int(k_neighbors)), max(1, n_patches - int(excl_mask[0].sum().item())))

    maps = torch.empty((n_imgs, h_p, w_p), device=device, dtype=torch.float32)
    for i in range(n_imgs):
        z = F.normalize(
            torch.as_tensor(np.asarray(tokens_4d[i]), device=device, dtype=torch.float32).reshape(n_patches, dim),
            dim=-1,
            eps=1e-12,
        )
        d2 = (2.0 - 2.0 * (z @ z.T)).clamp_min(0.0)
        d2.masked_fill_(excl_mask, float("inf"))
        maps[i] = d2.topk(k_eff, dim=1, largest=False).values.mean(dim=1).reshape(h_p, w_p)
    return maps
