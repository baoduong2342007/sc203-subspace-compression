"""Clean Global Adaptive-INT8 PCA + Stratified Multi-Scale Raw/3x3-Pooled & Position-Aware Coreset kNN."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F

from .calibration import KMeansRouter, dequantize_rows_int8, quantize_rows_int8


def quantize_int8_columns(matrix: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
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
class EncodedSubspaceHead:
    side: str
    mu_fp16: np.ndarray
    basis_q: np.ndarray
    basis_sc: np.ndarray
    dim: int
    m: int

    def deployed_bytes(self) -> int:
        return int(self.mu_fp16.nbytes + self.basis_q.nbytes + self.basis_sc.nbytes + 16)

    def load_gpu(self, device: torch.device) -> dict:
        mu = torch.as_tensor(self.mu_fp16, device=device, dtype=torch.float32)
        if self.m == 0:
            q_mat = torch.zeros((self.dim, 0), device=device, dtype=torch.float32)
        else:
            u_hat = dequantize_int8_columns(self.basis_q, self.basis_sc, device)
            q_mat, _ = torch.linalg.qr(u_hat, mode="reduced")
        return {"mu": mu, "Q": q_mat, "side": self.side, "m": self.m}


class GlobalPCADetector:
    """Exact SC203 B+ Adaptive-INT8 PCA detector fitted via two-pass Float64 streaming covariance."""

    def __init__(self, head: EncodedSubspaceHead):
        self.head = head

    def deployed_bytes(self) -> int:
        return self.head.deployed_bytes()

    @classmethod
    def fit(
        cls,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        ev_threshold: float = 0.99,
        image_batch: int = 16,
    ) -> "GlobalPCADetector":
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        total = n_imgs * h_p * w_p
        mu = torch.zeros(dim, dtype=torch.float64, device=device)
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float64)
            mu += blk.reshape(-1, dim).sum(dim=0)
        mu /= float(total)

        cov = torch.zeros((dim, dim), dtype=torch.float64, device=device)
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float64)
            c = blk.reshape(-1, dim) - mu
            cov += c.T @ c
        cov /= float(max(total - 1, 1))
        cov = 0.5 * (cov + cov.T)

        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp_min(0.0)
        evecs = evecs[:, order]
        cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-12)
        k_top = min(max(1, int(torch.searchsorted(cum, torch.tensor(ev_threshold, dtype=torch.float64, device=device)).item()) + 1), dim)
        k_minor = dim - k_top

        if k_top <= k_minor:
            side, m = "top", k_top
            u = evecs[:, :m].float().cpu()
        else:
            side, m = "minor", k_minor
            u = evecs[:, dim - m : dim].float().cpu() if m > 0 else torch.zeros((dim, 0), dtype=torch.float32)
        q, sc = quantize_int8_columns(u)
        return cls(EncodedSubspaceHead(
            side=side,
            mu_fp16=np.ascontiguousarray(mu.float().cpu().numpy().astype(np.float16)),
            basis_q=q,
            basis_sc=sc,
            dim=dim,
            m=m,
        ))

    def score_4d(
        self,
        tokens_4d: np.ndarray | torch.Tensor,
        device: torch.device,
        *,
        image_batch: int = 16,
    ) -> torch.Tensor:
        """Compute exact cancellation-free squared residual maps `(N, H_p, W_p)` on `device`."""
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        loaded = self.head.load_gpu(device)
        mu, q_mat, side, m = loaded["mu"], loaded["Q"], loaded["side"], loaded["m"]
        chunks = []
        for start in range(0, n_imgs, image_batch):
            blk = torch.as_tensor(np.asarray(tokens_4d[start : start + image_batch]), device=device, dtype=torch.float32)
            bsz = int(blk.shape[0])
            u = blk.reshape(-1, dim) - mu
            if side == "minor":
                err = (u @ q_mat).square().sum(dim=-1) if m > 0 else torch.zeros(u.shape[0], device=device)
            else:
                if m == 0:
                    err = u.square().sum(dim=-1)
                else:
                    resid = u - (u @ q_mat) @ q_mat.T
                    err = resid.square().sum(dim=-1)
            chunks.append(err.reshape(bsz, h_p, w_p))
        return torch.cat(chunks, dim=0)


def _normalized_grid_coords(h_p: int, w_p: int) -> np.ndarray:
    ys = np.linspace(0.0, 1.0, h_p, dtype=np.float32) if h_p > 1 else np.zeros(1, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, w_p, dtype=np.float32) if w_p > 1 else np.zeros(1, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.ravel(), xx.ravel()], axis=1)


def _pool_image_tokens(img_3d: torch.Tensor, pool_ksize: int) -> torch.Tensor:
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
    """Nested INT8 Greedy Coreset kNN (`4096` inside `16384`) supporting raw vs 3x3-pooled descriptors
    and exact chunked position-aware retrieval S_lambda(z, p) = min_j [||z - b_j||^2 + lambda*||p - p_j||^2].
    """

    def __init__(
        self,
        bank_q: np.ndarray,
        bank_sc: np.ndarray,
        coords_fp16: np.ndarray,
        *,
        pool_ksize: int = 1,
    ):
        self.bank_q = bank_q
        self.bank_sc = bank_sc
        self.coords_fp16 = coords_fp16
        self.pool_ksize = int(pool_ksize)
        self.size = int(bank_q.shape[0])
        self.dim = int(bank_q.shape[1])

    def deployed_bytes(self, m_limit: int | None = None, *, include_coords: bool = False) -> int:
        m = self.size if m_limit is None else min(self.size, int(m_limit))
        extra = (m * 4) if include_coords else 0
        return int(m * self.dim + m * 2 + extra + 16)

    @classmethod
    def fit(
        cls,
        tokens_4d: np.ndarray | torch.Tensor,
        router: KMeansRouter | None,
        device: torch.device,
        *,
        coreset_size: int = 16384,
        max_candidates: int = 65536,
        proj_dim: int = 64,
        pool_ksize: int = 3,
        spatial_weight_in_select: float = 0.0,
        seed: int = 0,
    ) -> "StratifiedCoresetKNNDetector":
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        n_patches = h_p * w_p
        rng = np.random.default_rng(seed)
        grid_coords = _normalized_grid_coords(h_p, w_p)
        cy = np.minimum((grid_coords[:, 0] * 4).astype(np.int64), 3)
        cx = np.minimum((grid_coords[:, 1] * 4).astype(np.int64), 3)
        cell_ids = cy * 4 + cx

        per_img_budget = max(1, min(n_patches, math.ceil(max_candidates / max(n_imgs, 1))))
        cand_chunks, coord_chunks = [], []
        for i in range(n_imgs):
            img_3d = torch.as_tensor(np.asarray(tokens_4d[i]), dtype=torch.float32)
            if pool_ksize > 1:
                img_3d = _pool_image_tokens(img_3d, pool_ksize)
            img_t = img_3d.reshape(n_patches, dim)
            if per_img_budget >= n_patches:
                cand_chunks.append(img_t.half().numpy())
                coord_chunks.append(grid_coords)
                continue

            used = np.zeros(n_patches, dtype=bool)
            chosen: list[int] = []
            for cid in range(16):
                locs = np.flatnonzero(cell_ids == cid)
                if locs.size > 0 and len(chosen) < per_img_budget:
                    p = int(rng.choice(locs))
                    chosen.append(p)
                    used[p] = True
            if router is not None and len(chosen) < per_img_budget:
                ids_t, _, _ = router.route_flat(img_t, device, top_m=1)
                ids_np = ids_t[:, 0].cpu().numpy()
                occ = np.unique(ids_np)
                rem_r = per_img_budget - len(chosen)
                base_r = max(1, min(2, rem_r // max(len(occ), 1)))
                for r_id in occ:
                    r_locs = np.flatnonzero((ids_np == r_id) & (~used))
                    if r_locs.size > 0:
                        picks = rng.choice(r_locs, min(base_r, r_locs.size), replace=False)
                        chosen.extend(picks.tolist())
                        used[picks] = True
            rem = per_img_budget - len(chosen)
            if rem > 0:
                avail = np.flatnonzero(~used)
                if avail.size > 0:
                    chosen.extend(rng.choice(avail, min(rem, avail.size), replace=False).tolist())
            sel = np.asarray(chosen[:per_img_budget], dtype=np.int64)
            cand_chunks.append(img_t[sel].half().numpy())
            coord_chunks.append(grid_coords[sel])

        cand_np = np.concatenate(cand_chunks, axis=0)
        coord_np = np.concatenate(coord_chunks, axis=0)
        if cand_np.shape[0] > max_candidates:
            keep = rng.choice(cand_np.shape[0], max_candidates, replace=False)
            cand_np = cand_np[keep]
            coord_np = coord_np[keep]

        cand_gpu = F.normalize(torch.as_tensor(cand_np, device=device, dtype=torch.float32), dim=-1, eps=1e-12)
        coord_gpu = torch.as_tensor(coord_np, device=device, dtype=torch.float32)
        n_cand = int(cand_gpu.shape[0])
        m_target = min(int(coreset_size), n_cand)

        gen = torch.Generator(device=device).manual_seed(seed)
        proj_mat = torch.randn((dim, min(proj_dim, dim)), generator=gen, device=device, dtype=torch.float32)
        proj_mat /= math.sqrt(float(proj_mat.shape[1]))
        cand_proj = cand_gpu @ proj_mat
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
        bank_q, bank_sc = quantize_rows_int8(cand_gpu[sel_t])
        chosen_coords = np.ascontiguousarray(coord_np[selected].astype(np.float16))
        return cls(bank_q, bank_sc, chosen_coords, pool_ksize=pool_ksize)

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
        n_imgs, h_p, w_p, dim = [int(s) for s in tokens_4d.shape]
        m_eff = self.size if m_limit is None else min(self.size, int(m_limit))
        k_max = min(max(k_neighbors), m_eff)
        bank = dequantize_rows_int8(self.bank_q[:m_eff], self.bank_sc[:m_eff], device, l2_norm=True)

        use_spatial = float(spatial_lambda) > 0.0
        bank_coords = torch.as_tensor(self.coords_fp16[:m_eff], device=device, dtype=torch.float32) if use_spatial else None
        bank_c_sq = bank_coords.square().sum(dim=1) if bank_coords is not None else None
        img_coords_1 = torch.as_tensor(_normalized_grid_coords(h_p, w_p), device=device, dtype=torch.float32) if use_spatial else None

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
            q_coords_all = img_coords_1.repeat(bsz, 1) if (use_spatial and img_coords_1 is not None) else None
            n_q = int(q_all.shape[0])
            top_chunks = []
            for qs in range(0, n_q, query_chunk):
                q = q_all[qs : qs + query_chunk]
                qc = q_coords_all[qs : qs + query_chunk] if q_coords_all is not None else None
                best: torch.Tensor | None = None
                for bs in range(0, m_eff, bank_chunk):
                    b = bank[bs : bs + bank_chunk]
                    d2 = (2.0 - 2.0 * (q @ b.T)).clamp_min(0.0)
                    if use_spatial and qc is not None and bank_coords is not None and bank_c_sq is not None:
                        bc = bank_coords[bs : bs + bank_chunk]
                        bc_sq = bank_c_sq[bs : bs + bank_chunk]
                        sp_d2 = (qc.square().sum(dim=1, keepdim=True) + bc_sq[None, :] - 2.0 * (qc @ bc.T)).clamp_min(0.0)
                        d2 = d2 + float(spatial_lambda) * sp_d2
                    loc = d2.topk(min(k_max, int(b.shape[0])), dim=1, largest=False).values
                    best = loc if best is None else torch.cat([best, loc], dim=1).topk(min(k_max, best.shape[1] + loc.shape[1]), dim=1, largest=False).values
                assert best is not None
                top_chunks.append(best)
            top_d2 = torch.cat(top_chunks, dim=0)
            for k in k_neighbors:
                out_lists[k].append(top_d2[:, : min(int(k), top_d2.shape[1])].mean(dim=1).reshape(bsz, h_p, w_p))
        return {k: torch.cat(v, dim=0) for k, v in out_lists.items()}
