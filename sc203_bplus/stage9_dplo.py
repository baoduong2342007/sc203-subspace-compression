"""Stage 9 — Direct Post-QR Leakage Optimization (S3 / DPLO) for SC203 (Strictly Additive).

Zero edits to locked Stage 4/7/8 core files. Implements exact post-QR leakage
optimization in rotated INT4 code space with unchanged SC3B serialization and
unchanged FP32 QR decoder:

  - Exact float64 post-QR projector objective J(K) = tr((K^T K)^{-1} K^T H_0 K)
  - Exact continuous-relaxation gradient 2 (I - P_K) H_0 K (K^T K)^{-1}
  - Exact parallel-axis second moment M_{fp16} around stored FP16 mean mu_{fp16}
  - Three exact-arithmetic-equivalent DPLO solvers:
      1) naive       : direct QR re-evaluation per candidate (reference)
      2) fast_lowrank: column-wise Rayleigh quotient with low-rank B_j, T_j rebuild
      3) fast_rank1  : column-wise Rayleigh quotient with O(D^2) incremental rank-1
                       downdate/update of B_K, T_K and periodic drift refresh
  - Full-alphabet 1D search {-7, ..., 7} in O(1) as well as +/-1 neighborhood ablation
  - O(1) singular-value necessary pre-filter delta_j * sqrt(d') >= eta + exact
    column-boundary SVD conditioning audit & rollback
  - Equal-compute control arms:
      * CD-Surrogate  : multi-sweep coordinate descent on GPTQ surrogate tr(E^T H E)
      * Projected-S2  : GPTQ on projected covariance Hessian P_perp Sigma P_perp
  - Optional Axis-D extensions: projector-preserving penalty alpha & robust moment mix
  - Full SC3B bank encoding & FP32 decoder parity audit (0 extra bytes, 0 inference changes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
from time import perf_counter
import tracemalloc
from typing import Any

import numpy as np
import torch

from .runners.stage7_v3_optim import (
    S2_GAMMA,
    _compute_gptq_upper_inv_factor,
    _pack_int4_signed,
)
from .stage8_mechanisms import (
    _build_hessian_in_transform_space,
    quantize_s2_gptq_generalized,
)
from .subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    allocate_columns_for_budget,
    dct2_matrix,
    load_class_bank,
    select_basis,
    serialize_class_bank,
    unpack_dequant_int4_columns,
)

INT4_MIN = -7
INT4_MAX = 7
INT4_ALPHABET = np.arange(INT4_MIN, INT4_MAX + 1, dtype=np.int16)

VALID_SOLVER_MODES = ("naive", "fast_lowrank", "fast_rank1")
VALID_STEP_MODES = ("pm1", "full_alphabet")
VALID_CAND_MODES = ("full", "grad_topk", "random_k")
VALID_COL_ORDERS = ("natural", "reverse", "eigval_desc", "grad_norm_desc")
VALID_SCALE_POLICIES = ("frozen_s2", "unit_norm_renorm")
VALID_MOMENT_MODES = ("cov_fp64", "second_moment_fp16")


@dataclass(frozen=True)
class DPLOConfig:
    """Configuration for Stage 9 S3 / DPLO integer-code refinement."""

    solver_mode: str = "fast_rank1"          # naive | fast_lowrank | fast_rank1
    step_mode: str = "full_alphabet"         # pm1 | full_alphabet
    cand_mode: str = "full"                  # full | grad_topk | random_k
    candidate_fraction: float = 1.0          # in (0, 1]
    col_order: str = "natural"               # natural | reverse | eigval_desc | grad_norm_desc
    max_sweeps: int = 2
    min_sigma: float = 0.50                  # 0.0 disables conditioning gate
    scale_policy: str = "frozen_s2"          # frozen_s2 | unit_norm_renorm
    moment_mode: str = "cov_fp64"            # cov_fp64 | second_moment_fp16
    alpha_projector: float = 0.0             # Axis D optional projector-preserving penalty
    tol: float = 1e-10                       # strict objective improvement threshold
    rank_tol: float = 1e-12                  # minimum orthogonal residual norm squared d'
    refresh_every: int = 16                  # periodic exact rebuild in fast_rank1
    decoder_obj_tol: float = 1e-3            # relative tolerance vs FP32 decoder audit
    seed: int = 20309
    track_peak_ram: bool = False

    def __post_init__(self) -> None:
        if self.solver_mode not in VALID_SOLVER_MODES:
            raise ValueError(f"Invalid solver_mode: {self.solver_mode}")
        if self.step_mode not in VALID_STEP_MODES:
            raise ValueError(f"Invalid step_mode: {self.step_mode}")
        if self.cand_mode not in VALID_CAND_MODES:
            raise ValueError(f"Invalid cand_mode: {self.cand_mode}")
        if not (0.0 < float(self.candidate_fraction) <= 1.0):
            raise ValueError(f"candidate_fraction must be in (0, 1], got {self.candidate_fraction}")
        if self.col_order not in VALID_COL_ORDERS:
            raise ValueError(f"Invalid col_order: {self.col_order}")
        if self.max_sweeps < 0:
            raise ValueError(f"max_sweeps must be >= 0, got {self.max_sweeps}")
        if self.min_sigma < 0.0:
            raise ValueError(f"min_sigma must be >= 0, got {self.min_sigma}")
        if self.scale_policy not in VALID_SCALE_POLICIES:
            raise ValueError(f"Invalid scale_policy: {self.scale_policy}")
        if self.moment_mode not in VALID_MOMENT_MODES:
            raise ValueError(f"Invalid moment_mode: {self.moment_mode}")
        if self.alpha_projector < 0.0:
            raise ValueError(f"alpha_projector must be >= 0, got {self.alpha_projector}")
        if self.refresh_every < 1:
            raise ValueError(f"refresh_every must be >= 1, got {self.refresh_every}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DPLOResult:
    """Refined INT4 codes, scales, and complete offline diagnostics."""

    codes: torch.Tensor               # (D, m) int16 CPU in [-7, 7]
    scales_fp16: np.ndarray           # (m,) float16
    initial_objective: float          # effective objective (with alpha if any)
    final_objective: float
    initial_raw_objective: float      # raw tr(P_K H_0)
    final_raw_objective: float
    sweeps_run: int
    candidate_evals: int
    accepted_updates: int
    rejected_rank: int
    rejected_sigma_prefilter: int
    column_rollbacks: int
    global_fallback: bool
    fallback_reason: str
    sigma_min_initial: float
    sigma_min_final: float
    condition_number_final: float
    pct_codes_flipped: float
    boundary_rate_pm7: float
    max_cache_drift: float
    elapsed_ms: float
    peak_ram_bytes: int

    def summary_dict(self) -> dict[str, Any]:
        return {
            "initial_objective": float(self.initial_objective),
            "final_objective": float(self.final_objective),
            "initial_raw_objective": float(self.initial_raw_objective),
            "final_raw_objective": float(self.final_raw_objective),
            "objective_delta": float(self.final_objective - self.initial_objective),
            "raw_objective_delta": float(self.final_raw_objective - self.initial_raw_objective),
            "sweeps_run": int(self.sweeps_run),
            "candidate_evals": int(self.candidate_evals),
            "accepted_updates": int(self.accepted_updates),
            "rejected_rank": int(self.rejected_rank),
            "rejected_sigma_prefilter": int(self.rejected_sigma_prefilter),
            "column_rollbacks": int(self.column_rollbacks),
            "global_fallback": bool(self.global_fallback),
            "fallback_reason": str(self.fallback_reason),
            "sigma_min_initial": float(self.sigma_min_initial),
            "sigma_min_final": float(self.sigma_min_final),
            "condition_number_final": float(self.condition_number_final),
            "pct_codes_flipped": float(self.pct_codes_flipped),
            "boundary_rate_pm7": float(self.boundary_rate_pm7),
            "max_cache_drift": float(self.max_cache_drift),
            "elapsed_ms": float(self.elapsed_ms),
            "peak_ram_bytes": int(self.peak_ram_bytes),
        }


# ---------------------------------------------------------------------------
# Moment, Packing, Objective & Gradient Primitives
# ---------------------------------------------------------------------------


def unpack_signed_int4_codes(packed: np.ndarray, dim: int) -> torch.Tensor:
    """Unpack SC3B uint8 packed nibbles back to exact signed int16 codes in [-7, 7]."""
    cols = int(packed.shape[1])
    if cols == 0:
        return torch.zeros((dim, 0), dtype=torch.int16)
    p = torch.as_tensor(packed, dtype=torch.uint8)
    low = (p & 0x0F).to(torch.int16) - 8
    high = ((p >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.empty((p.shape[0] * 2, cols), dtype=torch.int16)
    out[0::2, :] = low
    out[1::2, :] = high
    return out[:dim, :].contiguous()


def compute_second_moment_fp16_parallel_axis(
    cov_f64: torch.Tensor,
    mu_f64: torch.Tensor,
    mu_fp16: np.ndarray | torch.Tensor,
    n_tokens: int,
) -> torch.Tensor:
    """Exact float64 second moment around stored FP16 mean without rescanning tokens.

    M_{fp16} = ((N - 1) / N) * Sigma_{sample} + (mu_{fp64} - mu_{fp16})(mu_{fp64} - mu_{fp16})^T.
    """
    cov = cov_f64.to(device=torch.device("cpu"), dtype=torch.float64)
    cov = 0.5 * (cov + cov.T)
    bessel = float(max(int(n_tokens) - 1, 1)) / float(max(int(n_tokens), 1))
    mu64 = mu_f64.to(device=torch.device("cpu"), dtype=torch.float64).reshape(-1)
    if isinstance(mu_fp16, np.ndarray):
        mu16 = torch.as_tensor(mu_fp16.astype(np.float32), dtype=torch.float64).reshape(-1)
    else:
        mu16 = mu_fp16.to(device=torch.device("cpu"), dtype=torch.float32).to(torch.float64).reshape(-1)
    delta = mu64 - mu16
    m_mat = bessel * cov + torch.outer(delta, delta)
    return 0.5 * (m_mat + m_mat.T)


def build_rotated_moment(
    cov_f64: torch.Tensor,
    *,
    moment_mode: str = "cov_fp64",
    mu_f64: torch.Tensor | None = None,
    mu_fp16: np.ndarray | torch.Tensor | None = None,
    n_tokens: int | None = None,
    apply_left_dct: bool = True,
) -> torch.Tensor:
    """Build exact symmetric float64 moment H_0 = C_D M C_D^T (or M if apply_left_dct=False)."""
    cov_cpu = cov_f64.to(device=torch.device("cpu"), dtype=torch.float64)
    cov_cpu = 0.5 * (cov_cpu + cov_cpu.T)
    if moment_mode == "second_moment_fp16":
        if mu_f64 is None or mu_fp16 is None or n_tokens is None:
            raise ValueError("second_moment_fp16 requires mu_f64, mu_fp16, and n_tokens")
        m_mat = compute_second_moment_fp16_parallel_axis(cov_cpu, mu_f64, mu_fp16, n_tokens)
    elif moment_mode == "cov_fp64":
        if n_tokens is not None and n_tokens > 1:
            m_mat = (float(n_tokens - 1) / float(n_tokens)) * cov_cpu
        else:
            m_mat = cov_cpu
    else:
        raise ValueError(f"Unsupported moment_mode: {moment_mode}")

    if not apply_left_dct:
        return 0.5 * (m_mat + m_mat.T)
    dim = int(m_mat.shape[0])
    c_d = dct2_matrix(dim, dtype=torch.float64)
    h0 = c_d @ m_mat @ c_d.T
    return 0.5 * (h0 + h0.T)


def build_effective_symmetric_matrix(
    h0_f64: torch.Tensor,
    *,
    u_rot_ref: torch.Tensor | None = None,
    alpha_projector: float = 0.0,
) -> tuple[torch.Tensor, float]:
    """Build symmetric H_eff for optional Axis-D projector-preserving objective.

    Minimizing L(K)/c_M + alpha * ||P_K - P_{S,rot}||_F^2 / (2m) is equivalent (up to an
    additive constant) to minimizing tr(P_K H_eff) with:
        H_eff = H_0 / c_M - (alpha / m) * P_{S,rot}.
    When alpha_projector == 0.0, returns (H_0, 1.0) untouched.
    """
    h0 = 0.5 * (h0_f64.to(dtype=torch.float64) + h0_f64.to(dtype=torch.float64).T)
    if alpha_projector <= 0.0 or u_rot_ref is None or u_rot_ref.shape[1] == 0:
        return h0, 1.0
    u_ref = u_rot_ref.to(device=h0.device, dtype=torch.float64)
    m = int(u_ref.shape[1])
    # Reference normal energy c_M = max(tr(P_{S,rot} H_0), 1e-12)
    c_m = max(float((u_ref * (h0 @ u_ref)).sum().item()), 1e-12)
    p_ref = u_ref @ u_ref.T
    h_eff = (h0 / c_m) - (float(alpha_projector) / float(m)) * p_ref
    h_eff = 0.5 * (h_eff + h_eff.T)
    return h_eff, c_m


def _orthonormal_basis_f64(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Compute reduced float64 QR and verify full column rank."""
    x = mat.to(device=torch.device("cpu"), dtype=torch.float64)
    m = int(x.shape[1])
    if m == 0:
        return torch.zeros((x.shape[0], 0), dtype=torch.float64), torch.zeros((0, 0), dtype=torch.float64), True
    q, r = torch.linalg.qr(x, mode="reduced")
    r_diag = torch.abs(torch.diagonal(r))
    full_rank = bool(torch.all(r_diag > 1e-10 * max(float(r_diag.max().item()), 1.0)).item())
    if not full_rank:
        return q, r, False
    sv = torch.linalg.svdvals(x)
    full_rank = bool(float(sv.min().item()) > 1e-10 * max(float(sv.max().item()), 1.0))
    return q, r, full_rank


def compute_exact_qr_objective(codes: torch.Tensor, h_sym: torch.Tensor) -> float:
    """Exact post-QR objective J(K) = tr(Q^T H Q) in float64 via reduced QR."""
    k64 = codes.to(device=torch.device("cpu"), dtype=torch.float64)
    h64 = h_sym.to(device=torch.device("cpu"), dtype=torch.float64)
    if k64.shape[1] == 0:
        return 0.0
    q, _, full_rank = _orthonormal_basis_f64(k64)
    if not full_rank:
        return float("inf")
    return float((q * (h64 @ q)).sum().item())


def compute_exact_gram_objective(codes: torch.Tensor, h_sym: torch.Tensor) -> float:
    """Exact post-QR objective J(K) = tr((K^T K)^{-1} K^T H K) via stable Cholesky solve."""
    k64 = codes.to(device=torch.device("cpu"), dtype=torch.float64)
    h64 = h_sym.to(device=torch.device("cpu"), dtype=torch.float64)
    if k64.shape[1] == 0:
        return 0.0
    gram = k64.T @ k64
    gram = 0.5 * (gram + gram.T)
    rhs = k64.T @ (h64 @ k64)
    try:
        l_chol = torch.linalg.cholesky(gram)
        sol = torch.cholesky_solve(rhs, l_chol)
    except RuntimeError:
        return float("inf")
    return float(torch.trace(sol).item())


def compute_continuous_gradient(codes: torch.Tensor, h_sym: torch.Tensor) -> torch.Tensor:
    """Exact continuous-relaxation gradient nabla_K J(K) = 2 (I - P_K) H K (K^T K)^{-1}."""
    k64 = codes.to(device=torch.device("cpu"), dtype=torch.float64)
    h64 = h_sym.to(device=torch.device("cpu"), dtype=torch.float64)
    dim, m = int(k64.shape[0]), int(k64.shape[1])
    if m == 0:
        return torch.zeros((dim, 0), dtype=torch.float64)
    q, r, full_rank = _orthonormal_basis_f64(k64)
    if not full_rank:
        return torch.zeros((dim, m), dtype=torch.float64)
    # Using K = Q R: K (K^T K)^{-1} = Q R^{-T}, and (I - P_K) H Q = H Q - Q (Q^T H Q)
    hq = h64 @ q
    proj_hq = hq - q @ (q.T @ hq)
    # X = proj_hq R^{-T}  <=>  X R^T = proj_hq  <=>  R X^T = proj_hq^T
    grad_t = torch.linalg.solve_triangular(r, proj_hq.T, upper=True)
    return 2.0 * grad_t.T


def compute_scaled_conditioning(
    codes: torch.Tensor,
    scales_fp16: np.ndarray,
) -> tuple[float, float, int]:
    """Compute (sigma_min, condition_number, numerical_rank) of A = C_D^T K S.

    Since C_D is orthonormal, singular values of C_D^T K S equal singular values of K S.
    """
    k64 = codes.to(device=torch.device("cpu"), dtype=torch.float64)
    m = int(k64.shape[1])
    if m == 0:
        return 1.0, 1.0, 0
    s64 = torch.as_tensor(scales_fp16.astype(np.float32), dtype=torch.float64).clamp_min(1e-7)
    a_rot = k64 * s64[None, :]
    sv = torch.linalg.svdvals(a_rot)
    s_min = float(sv.min().item())
    s_max = float(sv.max().item())
    cond = float("inf") if s_min <= 1e-15 else (s_max / s_min)
    rank = int((sv > 1e-10 * max(s_max, 1.0)).sum().item())
    return s_min, cond, rank


def compute_unit_norm_scales_fp16(codes: torch.Tensor) -> np.ndarray:
    """Zero-byte FP16 scale policy normalizing each decoded column of A to unit L2 norm."""
    k64 = codes.to(device=torch.device("cpu"), dtype=torch.float64)
    m = int(k64.shape[1])
    if m == 0:
        return np.zeros((0,), dtype=np.float16)
    norms = torch.sqrt(k64.square().sum(dim=0)).clamp_min(1e-7)
    sc = (1.0 / norms).clamp_min(1e-7).to(torch.float32).to(torch.float16)
    return np.ascontiguousarray(sc.cpu().numpy())


def _resolve_scales_for_policy(
    codes: torch.Tensor,
    base_scales_fp16: np.ndarray,
    scale_policy: str,
) -> np.ndarray:
    if scale_policy == "frozen_s2":
        return np.ascontiguousarray(base_scales_fp16.astype(np.float16))
    if scale_policy == "unit_norm_renorm":
        return compute_unit_norm_scales_fp16(codes)
    raise ValueError(f"Invalid scale_policy: {scale_policy}")


def _choose_column_order(
    codes_f64: torch.Tensor,
    h_eff: torch.Tensor,
    col_order: str,
) -> list[int]:
    m = int(codes_f64.shape[1])
    if col_order == "natural":
        return list(range(m))
    if col_order == "reverse":
        return list(range(m - 1, -1, -1))
    if col_order == "eigval_desc":
        # Order columns by descending column Rayleigh energy (k_j^T H k_j)/(k_j^T k_j)
        hk = h_eff @ codes_f64
        num = (codes_f64 * hk).sum(dim=0)
        den = codes_f64.square().sum(dim=0).clamp_min(1e-12)
        rq = (num / den).tolist()
        return sorted(range(m), key=lambda j: (-float(rq[j]), j))
    if col_order == "grad_norm_desc":
        grad = compute_continuous_gradient(codes_f64, h_eff)
        gn = grad.square().sum(dim=0).tolist()
        return sorted(range(m), key=lambda j: (-float(gn[j]), j))
    raise ValueError(f"Invalid col_order: {col_order}")


def _select_coordinate_indices_for_column(
    dim: int,
    j: int,
    grad_col: torch.Tensor | None,
    cand_mode: str,
    candidate_fraction: float,
    rng: np.random.Generator,
) -> list[int]:
    k_sel = max(1, min(dim, int(math.ceil(float(dim) * float(candidate_fraction)))))
    if cand_mode == "full" or k_sel >= dim:
        return list(range(dim))
    if cand_mode == "grad_topk":
        assert grad_col is not None
        scores = grad_col.abs().tolist()
        # Deterministic tie-breaking by ascending coordinate index
        ranked = sorted(range(dim), key=lambda i: (-float(scores[i]), i))
        return ranked[:k_sel]
    if cand_mode == "random_k":
        idx = rng.choice(dim, size=k_sel, replace=False)
        return sorted(int(i) for i in idx.tolist())
    raise ValueError(f"Invalid cand_mode: {cand_mode}")


# ---------------------------------------------------------------------------
# DPLO-Naive (Exact Reference Solver)
# ---------------------------------------------------------------------------


def refine_int4_dplo_naive(
    codes_init: torch.Tensor,
    scales_fp16: np.ndarray,
    h0_f64: torch.Tensor,
    cfg: DPLOConfig,
    *,
    u_rot_ref: torch.Tensor | None = None,
) -> DPLOResult:
    """Reference exact-QR coordinate descent solver for correctness verification."""
    t0 = perf_counter()
    if cfg.track_peak_ram:
        tracemalloc.start()

    k_init = codes_init.to(device=torch.device("cpu"), dtype=torch.int16).clamp(INT4_MIN, INT4_MAX).clone()
    dim, m = int(k_init.shape[0]), int(k_init.shape[1])
    h0 = 0.5 * (h0_f64.to(device=torch.device("cpu"), dtype=torch.float64) + h0_f64.to(device=torch.device("cpu"), dtype=torch.float64).T)
    h_eff, _ = build_effective_symmetric_matrix(h0, u_rot_ref=u_rot_ref, alpha_projector=cfg.alpha_projector)
    sc_base = np.ascontiguousarray(scales_fp16.astype(np.float16))

    if m == 0:
        peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
        if cfg.track_peak_ram:
            tracemalloc.stop()
        return DPLOResult(
            codes=k_init,
            scales_fp16=sc_base,
            initial_objective=0.0,
            final_objective=0.0,
            initial_raw_objective=0.0,
            final_raw_objective=0.0,
            sweeps_run=0,
            candidate_evals=0,
            accepted_updates=0,
            rejected_rank=0,
            rejected_sigma_prefilter=0,
            column_rollbacks=0,
            global_fallback=False,
            fallback_reason="",
            sigma_min_initial=1.0,
            sigma_min_final=1.0,
            condition_number_final=1.0,
            pct_codes_flipped=0.0,
            boundary_rate_pm7=0.0,
            max_cache_drift=0.0,
            elapsed_ms=(perf_counter() - t0) * 1000.0,
            peak_ram_bytes=int(peak),
        )

    sigma_init, cond_init, rank_init = compute_scaled_conditioning(k_init, sc_base)
    init_obj = compute_exact_qr_objective(k_init, h_eff)
    init_raw = compute_exact_qr_objective(k_init, h0)

    if rank_init < m or not math.isfinite(init_obj):
        peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
        if cfg.track_peak_ram:
            tracemalloc.stop()
        return DPLOResult(
            codes=k_init,
            scales_fp16=sc_base,
            initial_objective=init_obj,
            final_objective=init_obj,
            initial_raw_objective=init_raw,
            final_raw_objective=init_raw,
            sweeps_run=0,
            candidate_evals=0,
            accepted_updates=0,
            rejected_rank=0,
            rejected_sigma_prefilter=0,
            column_rollbacks=0,
            global_fallback=True,
            fallback_reason="initial_rank_deficient",
            sigma_min_initial=sigma_init,
            sigma_min_final=sigma_init,
            condition_number_final=cond_init,
            pct_codes_flipped=0.0,
            boundary_rate_pm7=float((k_init.abs() == INT4_MAX).to(torch.float64).mean().item()),
            max_cache_drift=0.0,
            elapsed_ms=(perf_counter() - t0) * 1000.0,
            peak_ram_bytes=int(peak),
        )

    k_cur = k_init.clone()
    cur_obj = init_obj
    rng = np.random.default_rng(cfg.seed)
    candidate_evals = 0
    accepted_updates = 0
    rejected_rank = 0
    rejected_sigma = 0
    column_rollbacks = 0
    sweeps_run = 0

    for _sweep in range(cfg.max_sweeps):
        sweeps_run += 1
        improved_sweep = False
        k_f64 = k_cur.to(torch.float64)
        col_order = _choose_column_order(k_f64, h_eff, cfg.col_order)
        grad_mat = compute_continuous_gradient(k_f64, h_eff) if cfg.cand_mode == "grad_topk" else None

        for j in col_order:
            col_backup = k_cur[:, j].clone()
            obj_backup = cur_obj
            col_changed = False
            grad_col = grad_mat[:, j] if grad_mat is not None else None
            coord_order = _select_coordinate_indices_for_column(
                dim, j, grad_col, cfg.cand_mode, cfg.candidate_fraction, rng
            )

            for i in coord_order:
                old_val = int(k_cur[i, j].item())
                if cfg.step_mode == "pm1":
                    cands = [v for v in (old_val - 1, old_val + 1) if INT4_MIN <= v <= INT4_MAX]
                else:
                    cands = [v for v in range(INT4_MIN, INT4_MAX + 1) if v != old_val]

                best_val = old_val
                best_obj = cur_obj
                for cand_val in cands:
                    candidate_evals += 1
                    k_cur[i, j] = cand_val
                    cand_obj = compute_exact_qr_objective(k_cur, h_eff)
                    if not math.isfinite(cand_obj):
                        rejected_rank += 1
                        continue
                    if cand_obj < best_obj - cfg.tol:
                        best_val = cand_val
                        best_obj = cand_obj
                k_cur[i, j] = best_val
                if best_val != old_val:
                    cur_obj = best_obj
                    accepted_updates += 1
                    col_changed = True

            if col_changed:
                sc_cand = _resolve_scales_for_policy(k_cur, sc_base, cfg.scale_policy)
                s_min_c, _, rank_c = compute_scaled_conditioning(k_cur, sc_cand)
                if rank_c < m or (cfg.min_sigma > 0.0 and s_min_c < cfg.min_sigma):
                    k_cur[:, j] = col_backup
                    cur_obj = obj_backup
                    column_rollbacks += 1
                    rejected_sigma += 1
                else:
                    improved_sweep = True

        if not improved_sweep:
            break

    sc_final = _resolve_scales_for_policy(k_cur, sc_base, cfg.scale_policy)
    final_obj = compute_exact_qr_objective(k_cur, h_eff)
    final_raw = compute_exact_qr_objective(k_cur, h0)
    sigma_fin, cond_fin, rank_fin = compute_scaled_conditioning(k_cur, sc_final)

    global_fallback = False
    fallback_reason = ""
    if (
        rank_fin < m
        or not math.isfinite(final_obj)
        or final_obj > init_obj + 1e-9
        or (cfg.min_sigma > 0.0 and sigma_fin < cfg.min_sigma and sigma_init >= cfg.min_sigma)
    ):
        k_cur = k_init.clone()
        sc_final = sc_base.copy()
        final_obj = init_obj
        final_raw = init_raw
        sigma_fin, cond_fin, _ = compute_scaled_conditioning(k_cur, sc_final)
        global_fallback = True
        fallback_reason = "post_sweep_safety_gate"

    peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
    if cfg.track_peak_ram:
        tracemalloc.stop()

    pct_flipped = float((k_cur != k_init).to(torch.float64).mean().item()) * 100.0
    b_rate = float((k_cur.abs() == INT4_MAX).to(torch.float64).mean().item())
    return DPLOResult(
        codes=k_cur,
        scales_fp16=sc_final,
        initial_objective=init_obj,
        final_objective=final_obj,
        initial_raw_objective=init_raw,
        final_raw_objective=final_raw,
        sweeps_run=sweeps_run,
        candidate_evals=candidate_evals,
        accepted_updates=accepted_updates,
        rejected_rank=rejected_rank,
        rejected_sigma_prefilter=rejected_sigma,
        column_rollbacks=column_rollbacks,
        global_fallback=global_fallback,
        fallback_reason=fallback_reason,
        sigma_min_initial=sigma_init,
        sigma_min_final=sigma_fin,
        condition_number_final=cond_fin,
        pct_codes_flipped=pct_flipped,
        boundary_rate_pm7=b_rate,
        max_cache_drift=0.0,
        elapsed_ms=(perf_counter() - t0) * 1000.0,
        peak_ram_bytes=int(peak),
    )


# ---------------------------------------------------------------------------
# DPLO-Fast (Low-Rank Rebuild & Incremental Rank-1 Downdate/Update)
# ---------------------------------------------------------------------------


def _build_b_and_t_from_q(
    q_mat: torch.Tensor,
    h_eff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-rank construction of B = I - Q Q^T and T = B H B in O(D^2 m)."""
    dim = int(h_eff.shape[0])
    eye = torch.eye(dim, dtype=torch.float64)
    if q_mat.shape[1] == 0:
        return eye, h_eff.clone()
    b_mat = eye - q_mat @ q_mat.T
    b_mat = 0.5 * (b_mat + b_mat.T)
    hq = h_eff @ q_mat
    qhq = q_mat.T @ hq
    t_mat = h_eff - q_mat @ hq.T - hq @ q_mat.T + q_mat @ (qhq @ q_mat.T)
    t_mat = 0.5 * (t_mat + t_mat.T)
    return b_mat, t_mat


def _compute_gram_inv(k_f64: torch.Tensor) -> torch.Tensor:
    """Compute exact float64 (K^T K)^{-1} via Cholesky inverse."""
    gram = k_f64.T @ k_f64
    gram = 0.5 * (gram + gram.T)
    l_mat = torch.linalg.cholesky(gram)
    g_inv = torch.cholesky_inverse(l_mat)
    return 0.5 * (g_inv + g_inv.T)


def _refine_single_column_rayleigh(
    k_col: torch.Tensor,
    b_j: torch.Tensor,
    t_j: torch.Tensor,
    coord_order: list[int],
    *,
    step_mode: str,
    tol: float,
    rank_tol: float,
    delta_j: float,
    apply_sigma_prefilter: bool,
    min_sigma: float,
) -> tuple[torch.Tensor, bool, int, int, int, int, float]:
    """Exact O(1)-per-candidate Rayleigh coordinate refinement for a single column k_j."""
    k = k_col.clone()
    u = t_j @ k
    v = b_j @ k
    n = float((k @ u).item())
    d = float((k @ v).item())
    if d <= rank_tol:
        return k, False, 0, 0, 0, 0, 0.0

    t_diag = torch.diagonal(t_j).numpy()
    b_diag = torch.diagonal(b_j).numpy()
    u_np = u.numpy()
    v_np = v.numpy()
    k_np = k.numpy()
    t_np = t_j.numpy()
    b_np = b_j.numpy()

    min_d_sigma = (min_sigma / max(delta_j, 1e-12)) ** 2 if (apply_sigma_prefilter and min_sigma > 0.0) else 0.0
    cand_evals = 0
    accepted = 0
    rej_rank = 0
    rej_sigma = 0
    changed = False

    if step_mode == "pm1":
        for i in coord_order:
            old_val = int(round(float(k_np[i])))
            cur_q = n / d
            best_t = 0
            best_q = cur_q
            best_n = n
            best_d = d
            ui = float(u_np[i])
            vi = float(v_np[i])
            tii = float(t_diag[i])
            bii = float(b_diag[i])

            for step in (-1, 1):
                nv = old_val + step
                if nv < INT4_MIN or nv > INT4_MAX:
                    continue
                cand_evals += 1
                dc = d + 2.0 * step * vi + (step * step) * bii
                if dc <= rank_tol:
                    rej_rank += 1
                    continue
                if min_d_sigma > 0.0 and dc < min_d_sigma:
                    rej_sigma += 1
                    continue
                nc = n + 2.0 * step * ui + (step * step) * tii
                qc = nc / dc
                if qc < best_q - tol:
                    best_q = qc
                    best_t = step
                    best_n = nc
                    best_d = dc

            if best_t != 0:
                k_np[i] = float(old_val + best_t)
                u_np += best_t * t_np[:, i]
                v_np += best_t * b_np[:, i]
                n = best_n
                d = best_d
                accepted += 1
                changed = True
    else:
        # Full-alphabet 1D search over all 15 INT4 values {-7, ..., 7} in O(1) vectorized ops
        alph = INT4_ALPHABET.astype(np.float64)
        for i in coord_order:
            old_val = int(round(float(k_np[i])))
            cur_q = n / d
            ui = float(u_np[i])
            vi = float(v_np[i])
            tii = float(t_diag[i])
            bii = float(b_diag[i])

            steps = alph - float(old_val)
            nonzero = steps != 0.0
            steps_nz = steps[nonzero]
            cand_evals += int(steps_nz.size)

            dc = d + 2.0 * steps_nz * vi + (steps_nz * steps_nz) * bii
            ok_rank = dc > rank_tol
            rej_rank += int(np.sum(~ok_rank))
            if min_d_sigma > 0.0:
                ok_sigma = ok_rank & (dc >= min_d_sigma)
                rej_sigma += int(np.sum(ok_rank & (~ok_sigma)))
                valid = ok_sigma
            else:
                valid = ok_rank

            if not np.any(valid):
                continue

            steps_v = steps_nz[valid]
            dc_v = dc[valid]
            nc_v = n + 2.0 * steps_v * ui + (steps_v * steps_v) * tii
            qc_v = nc_v / dc_v

            # Deterministic tie-breaking: np.argmin returns smallest candidate code first
            best_idx = int(np.argmin(qc_v))
            best_q = float(qc_v[best_idx])
            if best_q < cur_q - tol:
                best_t = int(round(float(steps_v[best_idx])))
                k_np[i] = float(old_val + best_t)
                u_np += best_t * t_np[:, i]
                v_np += best_t * b_np[:, i]
                n = float(nc_v[best_idx])
                d = float(dc_v[best_idx])
                accepted += 1
                changed = True

    k_out = torch.as_tensor(k_np, dtype=torch.float64)
    # Measure cache drift against exact quadratic evaluation at end of column
    n_exact = float((k_out @ (t_j @ k_out)).item())
    d_exact = float((k_out @ (b_j @ k_out)).item())
    drift = abs((n / d) - (n_exact / max(d_exact, 1e-18))) if d_exact > rank_tol else 0.0
    return k_out, changed, cand_evals, accepted, rej_rank, rej_sigma, drift


def refine_int4_dplo_fast(
    codes_init: torch.Tensor,
    scales_fp16: np.ndarray,
    h0_f64: torch.Tensor,
    cfg: DPLOConfig,
    *,
    u_rot_ref: torch.Tensor | None = None,
) -> DPLOResult:
    """Fast exact Rayleigh coordinate refinement (low-rank rebuild or O(D^2) rank-1 incremental)."""
    t0 = perf_counter()
    if cfg.track_peak_ram:
        tracemalloc.start()

    k_init = codes_init.to(device=torch.device("cpu"), dtype=torch.int16).clamp(INT4_MIN, INT4_MAX).clone()
    dim, m = int(k_init.shape[0]), int(k_init.shape[1])
    h0 = 0.5 * (h0_f64.to(device=torch.device("cpu"), dtype=torch.float64) + h0_f64.to(device=torch.device("cpu"), dtype=torch.float64).T)
    h_eff, _ = build_effective_symmetric_matrix(h0, u_rot_ref=u_rot_ref, alpha_projector=cfg.alpha_projector)
    sc_base = np.ascontiguousarray(scales_fp16.astype(np.float16))

    if m == 0:
        peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
        if cfg.track_peak_ram:
            tracemalloc.stop()
        return DPLOResult(
            codes=k_init,
            scales_fp16=sc_base,
            initial_objective=0.0,
            final_objective=0.0,
            initial_raw_objective=0.0,
            final_raw_objective=0.0,
            sweeps_run=0,
            candidate_evals=0,
            accepted_updates=0,
            rejected_rank=0,
            rejected_sigma_prefilter=0,
            column_rollbacks=0,
            global_fallback=False,
            fallback_reason="",
            sigma_min_initial=1.0,
            sigma_min_final=1.0,
            condition_number_final=1.0,
            pct_codes_flipped=0.0,
            boundary_rate_pm7=0.0,
            max_cache_drift=0.0,
            elapsed_ms=(perf_counter() - t0) * 1000.0,
            peak_ram_bytes=int(peak),
        )

    sigma_init, cond_init, rank_init = compute_scaled_conditioning(k_init, sc_base)
    init_obj = compute_exact_qr_objective(k_init, h_eff)
    init_raw = compute_exact_qr_objective(k_init, h0)

    if rank_init < m or not math.isfinite(init_obj):
        peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
        if cfg.track_peak_ram:
            tracemalloc.stop()
        return DPLOResult(
            codes=k_init,
            scales_fp16=sc_base,
            initial_objective=init_obj,
            final_objective=init_obj,
            initial_raw_objective=init_raw,
            final_raw_objective=init_raw,
            sweeps_run=0,
            candidate_evals=0,
            accepted_updates=0,
            rejected_rank=0,
            rejected_sigma_prefilter=0,
            column_rollbacks=0,
            global_fallback=True,
            fallback_reason="initial_rank_deficient",
            sigma_min_initial=sigma_init,
            sigma_min_final=sigma_init,
            condition_number_final=cond_init,
            pct_codes_flipped=0.0,
            boundary_rate_pm7=float((k_init.abs() == INT4_MAX).to(torch.float64).mean().item()),
            max_cache_drift=0.0,
            elapsed_ms=(perf_counter() - t0) * 1000.0,
            peak_ram_bytes=int(peak),
        )

    k_cur = k_init.to(torch.float64).clone()
    sc_base_f64 = torch.as_tensor(sc_base.astype(np.float32), dtype=torch.float64).clamp_min(1e-7)
    rng = np.random.default_rng(cfg.seed)

    candidate_evals = 0
    accepted_updates = 0
    rejected_rank = 0
    rejected_sigma = 0
    column_rollbacks = 0
    max_cache_drift = 0.0
    sweeps_run = 0
    use_rank1 = cfg.solver_mode == "fast_rank1" and m > 1
    apply_prefilter = cfg.min_sigma > 0.0 and cfg.scale_policy == "frozen_s2"

    for _sweep in range(cfg.max_sweeps):
        sweeps_run += 1
        improved_sweep = False
        col_order = _choose_column_order(k_cur, h_eff, cfg.col_order)
        grad_mat = compute_continuous_gradient(k_cur, h_eff) if cfg.cand_mode == "grad_topk" else None

        # For fast_rank1, initialize full-matrix B_K, T_K, G_inv once per sweep
        b_k: torch.Tensor | None = None
        t_k: torch.Tensor | None = None
        g_inv: torch.Tensor | None = None
        updates_since_refresh = 0

        def _refresh_rank1_state() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            q_full, _, ok = _orthonormal_basis_f64(k_cur)
            if not ok:
                raise RuntimeError("Rank deficiency encountered during fast_rank1 refresh")
            b_mat, t_mat = _build_b_and_t_from_q(q_full, h_eff)
            g_inv_mat = _compute_gram_inv(k_cur)
            return b_mat, t_mat, g_inv_mat

        if use_rank1:
            b_k, t_k, g_inv = _refresh_rank1_state()

        for j in col_order:
            grad_col = grad_mat[:, j] if grad_mat is not None else None
            coord_order = _select_coordinate_indices_for_column(
                dim, j, grad_col, cfg.cand_mode, cfg.candidate_fraction, rng
            )

            if m == 1:
                b_j = torch.eye(dim, dtype=torch.float64)
                t_j = h_eff
            elif use_rank1:
                assert b_k is not None and t_k is not None and g_inv is not None
                # Exact rank-1 downdate from span(K) to span(K_{-j}) in O(D^2):
                # q_perp_j = K (G^{-1} e_j) / ||K (G^{-1} e_j)||_2
                z_j = k_cur @ g_inv[:, j]
                z_norm = float(torch.linalg.vector_norm(z_j).item())
                if z_norm <= 1e-12:
                    b_k, t_k, g_inv = _refresh_rank1_state()
                    updates_since_refresh = 0
                    z_j = k_cur @ g_inv[:, j]
                    z_norm = float(torch.linalg.vector_norm(z_j).item())
                p = z_j / z_norm
                h_p = h_eff @ p
                a = b_k @ h_p
                beta = float((p @ h_p).item())
                b_j = b_k + torch.outer(p, p)
                t_j = t_k + torch.outer(a, p) + torch.outer(p, a) + beta * torch.outer(p, p)
                b_j = 0.5 * (b_j + b_j.T)
                t_j = 0.5 * (t_j + t_j.T)
            else:
                # fast_lowrank: explicit QR of K_{-j} and low-rank B_j, T_j rebuild
                other_idx = [c for c in range(m) if c != j]
                q_minus, _, ok_minus = _orthonormal_basis_f64(k_cur[:, other_idx])
                if not ok_minus:
                    column_rollbacks += 1
                    continue
                b_j, t_j = _build_b_and_t_from_q(q_minus, h_eff)

            k_old = k_cur[:, j].clone()
            k_new, changed, ce, acc, rr, rs, drift = _refine_single_column_rayleigh(
                k_old,
                b_j,
                t_j,
                coord_order,
                step_mode=cfg.step_mode,
                tol=cfg.tol,
                rank_tol=cfg.rank_tol,
                delta_j=float(sc_base_f64[j].item()),
                apply_sigma_prefilter=apply_prefilter,
                min_sigma=cfg.min_sigma,
            )
            candidate_evals += ce
            rejected_rank += rr
            rejected_sigma += rs
            max_cache_drift = max(max_cache_drift, drift)

            if not changed:
                continue

            # Column-boundary exact conditioning & objective audit
            k_cur[:, j] = k_new
            sc_cand = _resolve_scales_for_policy(k_cur, sc_base, cfg.scale_policy)
            s_min_c, _, rank_c = compute_scaled_conditioning(k_cur, sc_cand)
            if rank_c < m or (cfg.min_sigma > 0.0 and s_min_c < cfg.min_sigma):
                k_cur[:, j] = k_old
                column_rollbacks += 1
                continue

            accepted_updates += acc
            improved_sweep = True

            if use_rank1:
                updates_since_refresh += 1
                if updates_since_refresh >= cfg.refresh_every or drift > 1e-8:
                    b_k, t_k, g_inv = _refresh_rank1_state()
                    updates_since_refresh = 0
                else:
                    # Exact rank-1 update from span(K_{-j}) to span(K_new) in O(D^2):
                    # q_new = B_j k_new / ||B_j k_new||_2, b = T_j q_new, gamma = q_new^T b
                    r_new = b_j @ k_new
                    r_norm = float(torch.linalg.vector_norm(r_new).item())
                    if r_norm <= 1e-12:
                        b_k, t_k, g_inv = _refresh_rank1_state()
                        updates_since_refresh = 0
                    else:
                        q_new = r_new / r_norm
                        b_vec = t_j @ q_new
                        gamma_new = float((q_new @ b_vec).item())
                        b_k = b_j - torch.outer(q_new, q_new)
                        t_k = t_j - torch.outer(b_vec, q_new) - torch.outer(q_new, b_vec) + gamma_new * torch.outer(q_new, q_new)
                        b_k = 0.5 * (b_k + b_k.T)
                        t_k = 0.5 * (t_k + t_k.T)
                        g_inv = _compute_gram_inv(k_cur)

        if not improved_sweep:
            break

    k_int = torch.round(k_cur).clamp(INT4_MIN, INT4_MAX).to(torch.int16)
    sc_final = _resolve_scales_for_policy(k_int, sc_base, cfg.scale_policy)
    final_obj = compute_exact_qr_objective(k_int, h_eff)
    final_raw = compute_exact_qr_objective(k_int, h0)
    sigma_fin, cond_fin, rank_fin = compute_scaled_conditioning(k_int, sc_final)

    global_fallback = False
    fallback_reason = ""
    if (
        rank_fin < m
        or not math.isfinite(final_obj)
        or final_obj > init_obj + 1e-9
        or (cfg.min_sigma > 0.0 and sigma_fin < cfg.min_sigma and sigma_init >= cfg.min_sigma)
    ):
        k_int = k_init.clone()
        sc_final = sc_base.copy()
        final_obj = init_obj
        final_raw = init_raw
        sigma_fin, cond_fin, _ = compute_scaled_conditioning(k_int, sc_final)
        global_fallback = True
        fallback_reason = "post_sweep_safety_gate"

    peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
    if cfg.track_peak_ram:
        tracemalloc.stop()

    pct_flipped = float((k_int != k_init).to(torch.float64).mean().item()) * 100.0
    b_rate = float((k_int.abs() == INT4_MAX).to(torch.float64).mean().item())
    return DPLOResult(
        codes=k_int,
        scales_fp16=sc_final,
        initial_objective=init_obj,
        final_objective=final_obj,
        initial_raw_objective=init_raw,
        final_raw_objective=final_raw,
        sweeps_run=sweeps_run,
        candidate_evals=candidate_evals,
        accepted_updates=accepted_updates,
        rejected_rank=rejected_rank,
        rejected_sigma_prefilter=rejected_sigma,
        column_rollbacks=column_rollbacks,
        global_fallback=global_fallback,
        fallback_reason=fallback_reason,
        sigma_min_initial=sigma_init,
        sigma_min_final=sigma_fin,
        condition_number_final=cond_fin,
        pct_codes_flipped=pct_flipped,
        boundary_rate_pm7=b_rate,
        max_cache_drift=float(max_cache_drift),
        elapsed_ms=(perf_counter() - t0) * 1000.0,
        peak_ram_bytes=int(peak),
    )


def refine_int4_dplo(
    codes_init: torch.Tensor,
    scales_fp16: np.ndarray,
    h0_f64: torch.Tensor,
    cfg: DPLOConfig | None = None,
    *,
    u_rot_ref: torch.Tensor | None = None,
) -> DPLOResult:
    """Unified entry point dispatching to naive, fast_lowrank, or fast_rank1 DPLO."""
    c = cfg if cfg is not None else DPLOConfig()
    if c.solver_mode == "naive":
        return refine_int4_dplo_naive(codes_init, scales_fp16, h0_f64, c, u_rot_ref=u_rot_ref)
    return refine_int4_dplo_fast(codes_init, scales_fp16, h0_f64, c, u_rot_ref=u_rot_ref)


# ---------------------------------------------------------------------------
# Axis-A Equal-Compute Control Arms: CD-Surrogate & Projected-S2
# ---------------------------------------------------------------------------


def refine_int4_cd_surrogate(
    codes_init: torch.Tensor,
    scales_fp16: np.ndarray,
    v_rot_f64: torch.Tensor,
    h_gptq_f64: torch.Tensor,
    h0_f64: torch.Tensor,
    cfg: DPLOConfig,
) -> DPLOResult:
    """Equal-compute control: multi-sweep coordinate descent on GPTQ surrogate tr(E^T H_gptq E).

    Isolates the benefit of the exact Post-QR projector objective from generic multi-pass
    discrete coordinate refinement.
    """
    t0 = perf_counter()
    if cfg.track_peak_ram:
        tracemalloc.start()

    k_init = codes_init.to(device=torch.device("cpu"), dtype=torch.int16).clamp(INT4_MIN, INT4_MAX).clone()
    dim, m = int(k_init.shape[0]), int(k_init.shape[1])
    sc_base = np.ascontiguousarray(scales_fp16.astype(np.float16))
    h_g = 0.5 * (h_gptq_f64.to(device=torch.device("cpu"), dtype=torch.float64) + h_gptq_f64.to(device=torch.device("cpu"), dtype=torch.float64).T)
    h0 = 0.5 * (h0_f64.to(device=torch.device("cpu"), dtype=torch.float64) + h0_f64.to(device=torch.device("cpu"), dtype=torch.float64).T)
    v64 = v_rot_f64.to(device=torch.device("cpu"), dtype=torch.float64)

    if m == 0:
        peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
        if cfg.track_peak_ram:
            tracemalloc.stop()
        return DPLOResult(
            codes=k_init, scales_fp16=sc_base, initial_objective=0.0, final_objective=0.0,
            initial_raw_objective=0.0, final_raw_objective=0.0, sweeps_run=0, candidate_evals=0,
            accepted_updates=0, rejected_rank=0, rejected_sigma_prefilter=0, column_rollbacks=0,
            global_fallback=False, fallback_reason="", sigma_min_initial=1.0, sigma_min_final=1.0,
            condition_number_final=1.0, pct_codes_flipped=0.0, boundary_rate_pm7=0.0,
            max_cache_drift=0.0, elapsed_ms=(perf_counter() - t0) * 1000.0, peak_ram_bytes=int(peak),
        )

    s_eff = torch.as_tensor(sc_base.astype(np.float32), dtype=torch.float64).clamp_min(1e-7)

    def _surr_obj(k_mat: torch.Tensor) -> float:
        e = k_mat * s_eff[None, :] - v64
        return float((e * (h_g @ e)).sum().item())

    k_cur = k_init.to(torch.float64).clone()
    init_surr = _surr_obj(k_cur)
    init_raw = compute_exact_qr_objective(k_cur, h0)
    sigma_init, _, _ = compute_scaled_conditioning(k_cur, sc_base)

    h_np = h_g.numpy()
    h_diag = np.diagonal(h_np)
    alph = INT4_ALPHABET.astype(np.float64)
    rng = np.random.default_rng(cfg.seed)

    candidate_evals = 0
    accepted_updates = 0
    column_rollbacks = 0
    sweeps_run = 0

    for _sweep in range(cfg.max_sweeps):
        sweeps_run += 1
        improved_sweep = False
        e_mat = k_cur * s_eff[None, :] - v64
        grad_surr = 2.0 * (h_g @ e_mat) * s_eff[None, :]
        col_order = list(range(m)) if cfg.col_order != "reverse" else list(range(m - 1, -1, -1))

        for j in col_order:
            delta_j = float(s_eff[j].item())
            k_old = k_cur[:, j].clone()
            k_np = k_cur[:, j].numpy().copy()
            e_col = (k_np * delta_j) - v64[:, j].numpy()
            g_col = h_np @ e_col

            coord_order = _select_coordinate_indices_for_column(
                dim, j, grad_surr[:, j] if cfg.cand_mode == "grad_topk" else None,
                cfg.cand_mode, cfg.candidate_fraction, rng
            )
            col_changed = False
            col_acc = 0

            for i in coord_order:
                old_val = int(round(float(k_np[i])))
                if cfg.step_mode == "pm1":
                    steps = np.array([s for s in (-1.0, 1.0) if INT4_MIN <= old_val + s <= INT4_MAX], dtype=np.float64)
                else:
                    steps = alph[alph != float(old_val)] - float(old_val)
                if steps.size == 0:
                    continue
                candidate_evals += int(steps.size)
                ds = steps * delta_j
                deltas = 2.0 * ds * float(g_col[i]) + (ds * ds) * float(h_diag[i])
                best_idx = int(np.argmin(deltas))
                if float(deltas[best_idx]) < -cfg.tol:
                    best_t = int(round(float(steps[best_idx])))
                    k_np[i] = float(old_val + best_t)
                    g_col += (best_t * delta_j) * h_np[:, i]
                    col_acc += 1
                    col_changed = True

            if col_changed:
                k_cur[:, j] = torch.as_tensor(k_np, dtype=torch.float64)
                s_min_c, _, rank_c = compute_scaled_conditioning(k_cur, sc_base)
                if rank_c < m or (cfg.min_sigma > 0.0 and s_min_c < cfg.min_sigma):
                    k_cur[:, j] = k_old
                    column_rollbacks += 1
                else:
                    accepted_updates += col_acc
                    improved_sweep = True

        if not improved_sweep:
            break

    k_int = torch.round(k_cur).clamp(INT4_MIN, INT4_MAX).to(torch.int16)
    final_surr = _surr_obj(k_int.to(torch.float64))
    final_raw = compute_exact_qr_objective(k_int, h0)
    sigma_fin, cond_fin, rank_fin = compute_scaled_conditioning(k_int, sc_base)

    global_fallback = False
    fallback_reason = ""
    if rank_fin < m or final_surr > init_surr + 1e-9 or (cfg.min_sigma > 0.0 and sigma_fin < cfg.min_sigma and sigma_init >= cfg.min_sigma):
        k_int = k_init.clone()
        final_surr = init_surr
        final_raw = init_raw
        sigma_fin, cond_fin, _ = compute_scaled_conditioning(k_int, sc_base)
        global_fallback = True
        fallback_reason = "post_sweep_safety_gate"

    peak = tracemalloc.get_traced_memory()[1] if cfg.track_peak_ram else 0
    if cfg.track_peak_ram:
        tracemalloc.stop()

    return DPLOResult(
        codes=k_int,
        scales_fp16=sc_base,
        initial_objective=init_surr,
        final_objective=final_surr,
        initial_raw_objective=init_raw,
        final_raw_objective=final_raw,
        sweeps_run=sweeps_run,
        candidate_evals=candidate_evals,
        accepted_updates=accepted_updates,
        rejected_rank=0,
        rejected_sigma_prefilter=0,
        column_rollbacks=column_rollbacks,
        global_fallback=global_fallback,
        fallback_reason=fallback_reason,
        sigma_min_initial=sigma_init,
        sigma_min_final=sigma_fin,
        condition_number_final=cond_fin,
        pct_codes_flipped=float((k_int != k_init).to(torch.float64).mean().item()) * 100.0,
        boundary_rate_pm7=float((k_int.abs() == INT4_MAX).to(torch.float64).mean().item()),
        max_cache_drift=0.0,
        elapsed_ms=(perf_counter() - t0) * 1000.0,
        peak_ram_bytes=int(peak),
    )


def quantize_projected_s2_columns(
    u_true: torch.Tensor,
    cov_f64: torch.Tensor,
    *,
    gamma: float = S2_GAMMA,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Projected-S2 control: Left-DCT GPTQ using projected Hessian P_perp Sigma P_perp.

    Matches the tighter numerator ||M^{1/2} (I - P_S) E||_F^2 of Proposition 1 / Theorem M3.1.
    """
    dim, cols = int(u_true.shape[0]), int(u_true.shape[1])
    packed_rows = (dim + 1) // 2
    if cols == 0:
        return (
            np.zeros((packed_rows, 0), dtype=np.uint8),
            np.zeros((0,), dtype=np.float16),
            {"solver": "projected_s2", "gamma": float(gamma), "extra_jitter": 0.0},
        )

    u_32 = u_true.float().cpu()
    u_64 = u_true.to(device=torch.device("cpu"), dtype=torch.float64)
    c_d_32 = dct2_matrix(dim, dtype=torch.float32)
    c_d_64 = dct2_matrix(dim, dtype=torch.float64)
    v_32 = c_d_32 @ u_32
    v_64 = c_d_64 @ u_64

    scales_fp16 = (v_32.abs().amax(dim=0) / 7.0).clamp_min(1e-7).to(torch.float16)
    s_eff = scales_fp16.float().clamp_min(1e-7).to(torch.float64)

    cov_cpu = cov_f64.to(device=torch.device("cpu"), dtype=torch.float64)
    cov_cpu = 0.5 * (cov_cpu + cov_cpu.T)
    p_perp = torch.eye(dim, dtype=torch.float64) - u_64 @ u_64.T
    cov_perp = p_perp @ cov_cpu @ p_perp
    cov_perp = 0.5 * (cov_perp + cov_perp.T)

    h_mat = c_d_64 @ cov_perp @ c_d_64.T
    h_mat = 0.5 * (h_mat + h_mat.T)
    damp = float(gamma) * float(torch.trace(cov_cpu).item()) / float(dim)
    if damp <= 0.0:
        damp = 1e-12
    h_mat.diagonal().add_(damp)

    diag_h = torch.diagonal(h_mat).tolist()
    perm = torch.tensor(sorted(range(dim), key=lambda i: (-float(diag_h[i]), i)), dtype=torch.long)
    h_p = h_mat[perm][:, perm]
    w_p = v_64[perm, :].clone()
    r_mat, extra_jitter = _compute_gptq_upper_inv_factor(h_p)

    q_p = torch.empty((dim, cols), dtype=torch.int16)
    for i in range(dim):
        w_i = w_p[i, :]
        q_i = torch.round(w_i / s_eff).clamp(-7.0, 7.0)
        q_p[i, :] = q_i.to(torch.int16)
        err_i = (w_i - q_i * s_eff) / r_mat[i, i]
        if i + 1 < dim:
            w_p[i + 1 :, :] -= r_mat[i, i + 1 :].unsqueeze(1) * err_i.unsqueeze(0)

    q_nat = torch.empty_like(q_p)
    q_nat[perm, :] = q_p
    packed, sc_np = _pack_int4_signed(q_nat, scales_fp16)
    return packed, sc_np, {
        "solver": "projected_s2",
        "gamma": float(gamma),
        "extra_jitter": float(extra_jitter),
    }


# ---------------------------------------------------------------------------
# Full SC3B Bank Encoder & FP32 Decoder Audit (0 Extra Bytes)
# ---------------------------------------------------------------------------


def audit_dplo_decoder_parity(
    payload: bytes,
    m_build_list: list[torch.Tensor],
    expected_raw_objs: list[float],
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Audit actual SC3B FP32 decoder output against rotated float64 DPLO objective."""
    bank = load_class_bank(payload, device=device)
    decoder_objs: list[float] = []
    abs_diffs: list[float] = []
    rel_diffs: list[float] = []
    ortho_errs: list[float] = []
    for s_idx, (hd, m_b, exp_obj) in enumerate(zip(bank["heads"], m_build_list, expected_raw_objs, strict=True)):
        q_mat = hd["Q"].to(device=torch.device("cpu"), dtype=torch.float64)
        m_cpu = m_b.to(device=torch.device("cpu"), dtype=torch.float64)
        m_cols = int(q_mat.shape[1])
        if m_cols == 0:
            decoder_objs.append(0.0)
            abs_diffs.append(0.0)
            rel_diffs.append(0.0)
            ortho_errs.append(0.0)
            continue
        dec_obj = float((q_mat * (m_cpu @ q_mat)).sum().item())
        ortho_err = float(torch.linalg.norm(q_mat.T @ q_mat - torch.eye(m_cols, dtype=torch.float64), ord="fro").item())
        ad = abs(dec_obj - float(exp_obj))
        rd = ad / max(abs(float(exp_obj)), 1e-12)
        decoder_objs.append(dec_obj)
        abs_diffs.append(ad)
        rel_diffs.append(rd)
        ortho_errs.append(ortho_err)
    return {
        "decoder_objectives": decoder_objs,
        "expected_objectives": [float(x) for x in expected_raw_objs],
        "max_abs_diff": float(max(abs_diffs) if abs_diffs else 0.0),
        "max_rel_diff": float(max(rel_diffs) if rel_diffs else 0.0),
        "max_qr_ortho_err": float(max(ortho_errs) if ortho_errs else 0.0),
    }


def encode_stage9_dplo_bank(
    spectra: list[PCASpectrum],
    covs_f64: list[torch.Tensor],
    *,
    budget_bytes: int | None,
    side_mode: str = "adaptive",
    init_mode: str = "s2",                 # s2 | rtn | s1 | projected_s2
    refine_mode: str = "dplo",             # dplo | cd_surrogate | none
    dplo_cfg: DPLOConfig | None = None,
    gamma: float = S2_GAMMA,
    allocation_mode: str = "equal",
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    use_qr: bool = True,
    mus_f64: list[torch.Tensor] | None = None,
    extra_moment_mix_list: list[torch.Tensor] | None = None,
    moment_mix_beta: float = 0.0,
    extra_meta_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode multi-scale SC3B bank with Stage 9 S3/DPLO (strictly identical byte layout to S2).

    Note: `extra_meta_fields` defaults to None so the JSON header length is bit-identical to S2,
    guaranteeing exact 0-byte difference against S2 under all hard byte caps.
    """
    cfg_dplo = dplo_cfg if dplo_cfg is not None else DPLOConfig()
    codec_name = "int4_dct"
    cfg_alloc = SubspaceCodecConfig(
        side_mode=side_mode,
        codec="int4_dct",
        minor_strategy="contiguous",
        use_qr=use_qr,
        budget_bytes=budget_bytes,
        allocation_mode=allocation_mode,
        scale_weights=scale_weights,
    )
    caps, alloc_ok = allocate_columns_for_budget(spectra, cfg_alloc)

    def _encode_once(cur_caps: list[int]) -> tuple[bytes, dict, list[torch.Tensor], list[dict[str, Any]], list[torch.Tensor], list[float]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        true_bases: list[torch.Tensor] = []
        scale_diags: list[dict[str, Any]] = []
        m_build_list: list[torch.Tensor] = []
        expected_raw_objs: list[float] = []

        for s_idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(
                sp, side_mode, max_cols=cap, minor_strategy="contiguous"
            )
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            mu64 = mus_f64[s_idx] if (mus_f64 is not None) else sp.mu.to(dtype=torch.float64)

            # 1) Initialize INT4 codes & scales
            if init_mode == "s2":
                packed_init, sc_init, init_diag = quantize_s2_gptq_generalized(
                    u_true, covs_f64[s_idx], transform="left_dct", solver="gptq", gamma=gamma
                )
            elif init_mode == "rtn":
                packed_init, sc_init, init_diag = quantize_s2_gptq_generalized(
                    u_true, covs_f64[s_idx], transform="left_dct", solver="rtn", gamma=gamma
                )
            elif init_mode == "s1":
                packed_init, sc_init, init_diag = quantize_s2_gptq_generalized(
                    u_true, covs_f64[s_idx], transform="left_dct", solver="rtn", use_s1_clip=True, gamma=gamma
                )
            elif init_mode == "projected_s2":
                packed_init, sc_init, init_diag = quantize_projected_s2_columns(
                    u_true, covs_f64[s_idx], gamma=gamma
                )
            else:
                raise ValueError(f"Unsupported init_mode: {init_mode}")

            # 2) Build exact second moment M and rotated H_0 = C_D M C_D^T
            m_mat = build_rotated_moment(
                covs_f64[s_idx],
                moment_mode=cfg_dplo.moment_mode,
                mu_f64=mu64,
                mu_fp16=mu_fp16,
                n_tokens=sp.n_tokens,
                apply_left_dct=False,
            )
            if extra_moment_mix_list is not None and moment_mix_beta > 0.0:
                m_extra = extra_moment_mix_list[s_idx].to(device=torch.device("cpu"), dtype=torch.float64)
                m_extra = 0.5 * (m_extra + m_extra.T)
                m_mat = (1.0 - float(moment_mix_beta)) * m_mat + float(moment_mix_beta) * m_extra
                m_mat = 0.5 * (m_mat + m_mat.T)
            c_d_64 = dct2_matrix(dim, dtype=torch.float64)
            h0 = c_d_64 @ m_mat @ c_d_64.T
            h0 = 0.5 * (h0 + h0.T)
            m_build_list.append(m_mat)

            # 3) Refine INT4 codes
            if refine_mode == "none" or m == 0:
                packed_final, sc_final = packed_init, sc_init
                codes_init = unpack_signed_int4_codes(packed_init, dim)
                raw_obj = compute_exact_qr_objective(codes_init, h0) if m > 0 else 0.0
                s_min_i, cond_i, _ = compute_scaled_conditioning(codes_init, sc_init)
                ref_diag = {
                    "init_mode": init_mode,
                    "refine_mode": refine_mode,
                    "initial_raw_objective": raw_obj,
                    "final_raw_objective": raw_obj,
                    "sigma_min_initial": s_min_i,
                    "sigma_min_final": s_min_i,
                    "condition_number_final": cond_i,
                    "global_fallback": False,
                    "elapsed_ms": 0.0,
                    "pct_codes_flipped": 0.0,
                    "accepted_updates": 0,
                    "candidate_evals": 0,
                    "column_rollbacks": 0,
                }
                expected_raw_objs.append(raw_obj)
            elif refine_mode == "dplo":
                codes_init = unpack_signed_int4_codes(packed_init, dim)
                u_rot_ref = (c_d_64 @ u_true.to(dtype=torch.float64)) if cfg_dplo.alpha_projector > 0.0 else None
                res = refine_int4_dplo(codes_init, sc_init, h0, cfg_dplo, u_rot_ref=u_rot_ref)
                packed_final, sc_final = _pack_int4_signed(res.codes, torch.as_tensor(res.scales_fp16, dtype=torch.float16))
                ref_diag = {"init_mode": init_mode, "refine_mode": refine_mode, **res.summary_dict()}
                expected_raw_objs.append(res.final_raw_objective)
            elif refine_mode == "cd_surrogate":
                codes_init = unpack_signed_int4_codes(packed_init, dim)
                v_64 = c_d_64 @ u_true.to(dtype=torch.float64)
                h_gptq = _build_hessian_in_transform_space(
                    covs_f64[s_idx], transform="left_dct", gamma=gamma, hessian_mode="full", offdiag_lambda=1.0
                )
                res = refine_int4_cd_surrogate(codes_init, sc_init, v_64, h_gptq, h0, cfg_dplo)
                packed_final, sc_final = _pack_int4_signed(res.codes, torch.as_tensor(res.scales_fp16, dtype=torch.float16))
                ref_diag = {"init_mode": init_mode, "refine_mode": refine_mode, **res.summary_dict()}
                expected_raw_objs.append(res.final_raw_objective)
            else:
                raise ValueError(f"Unsupported refine_mode: {refine_mode}")

            arrs = {"mu": mu_fp16, "basis": packed_final, "scales": sc_final}
            sm = {
                "dim": dim,
                "m": m,
                "full_m": full_m,
                "k_top": sp.k_top,
                "side": chosen_side,
                "codec": codec_name,
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            scale_metas.append(sm)
            true_bases.append(u_true)
            scale_diags.append({"init_diag": init_diag, **ref_diag})
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])

        header: dict[str, Any] = {
            "v": 1,
            "side_mode": cfg_alloc.side_mode,
            "codec": codec_name,
            "use_qr": cfg_alloc.use_qr,
            "minor_strategy": cfg_alloc.minor_strategy,
            "alloc": cfg_alloc.allocation_mode,
            "sw": list(cfg_alloc.scale_weights),
            "scales": scale_metas,
            "extra_arrays": {},
        }
        if extra_meta_fields:
            header["meta"] = extra_meta_fields
        raw_bytes = serialize_class_bank(header, ordered_arrs)
        return raw_bytes, header, true_bases, scale_diags, m_build_list, expected_raw_objs

    raw_bytes, header, true_bases, scale_diags, m_build_list, expected_raw_objs = _encode_once(caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header, true_bases, scale_diags, m_build_list, expected_raw_objs = _encode_once(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    decoder_audit = audit_dplo_decoder_parity(raw_bytes, m_build_list, expected_raw_objs, device=torch.device("cpu"))

    # Safety fallback to pure init_mode if FP32 decoder parity fails beyond configured tolerance
    decoder_fallback = False
    if refine_mode != "none" and decoder_audit["max_rel_diff"] > cfg_dplo.decoder_obj_tol:
        fb = encode_stage9_dplo_bank(
            spectra,
            covs_f64,
            budget_bytes=budget_bytes,
            side_mode=side_mode,
            init_mode=init_mode,
            refine_mode="none",
            dplo_cfg=cfg_dplo,
            gamma=gamma,
            allocation_mode=allocation_mode,
            scale_weights=scale_weights,
            use_qr=use_qr,
            mus_f64=mus_f64,
            extra_meta_fields=extra_meta_fields,
        )
        fb["decoder_fallback"] = True
        fb["failed_decoder_audit"] = decoder_audit
        return fb

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "scale_diags": scale_diags,
        "decoder_audit": decoder_audit,
        "decoder_fallback": decoder_fallback,
        "raw_bytes": len(raw_bytes),
        "slack_bytes": (int(budget_bytes) - len(raw_bytes)) if budget_bytes is not None else 0,
        "feasible": bool(feasible),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "payload_sha256": sha256(raw_bytes).hexdigest(),
    }


def compute_subspace_geometry_metrics(
    u_ref: torch.Tensor,
    q_mat: torch.Tensor,
) -> dict[str, float]:
    """Compute principal angles (max, mean in degrees) and projector Frobenius distance ||P_Q - P_S||_F."""
    u64 = u_ref.to(device=torch.device("cpu"), dtype=torch.float64)
    q64 = q_mat.to(device=torch.device("cpu"), dtype=torch.float64)
    m = int(u64.shape[1])
    if m == 0 or q64.shape[1] == 0:
        return {
            "max_principal_angle_deg": 0.0,
            "mean_principal_angle_deg": 0.0,
            "projector_frob_dist": 0.0,
        }
    sv = torch.linalg.svdvals(u64.T @ q64).clamp(0.0, 1.0)
    angles_rad = torch.acos(sv)
    angles_deg = angles_rad * (180.0 / math.pi)
    # ||P_Q - P_S||_F^2 = 2 * sum(sin^2(theta_i)) = 2 * (m - sum(cos^2(theta_i)))
    sin_sq = (1.0 - sv.square()).clamp_min(0.0)
    frob_dist = float(math.sqrt(2.0 * float(sin_sq.sum().item())))
    return {
        "max_principal_angle_deg": float(angles_deg.max().item()),
        "mean_principal_angle_deg": float(angles_deg.mean().item()),
        "projector_frob_dist": frob_dist,
    }
