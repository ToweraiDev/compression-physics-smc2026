from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .frontier import compute_gec0, soft_clamp_gec0

# ----------------------------
# Transforms (GEC0 -> t)
# ----------------------------

def odds(g: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    g = np.clip(g, eps, 1.0 - eps)
    return g / (1.0 - g)

def sqrt_odds(g: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return np.sqrt(odds(g, eps=eps))

def logit(g: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    g = np.clip(g, eps, 1.0 - eps)
    return np.log(g / (1.0 - g))

def transform_gec0_to_t(g: np.ndarray, transform: str, eps: float = 1e-9) -> np.ndarray:
    transform = transform.lower()
    if transform in ("odds", "o"):
        return odds(g, eps=eps)
    if transform in ("sqrt_odds", "sqrtodds", "sqrt-odds", "so"):
        return sqrt_odds(g, eps=eps)
    if transform in ("logit", "l"):
        return logit(g, eps=eps)
    raise ValueError(f"Unknown transform: {transform}")

# ----------------------------
# Pair-and-merge transitions
# ----------------------------

def pair_and_merge_transitions(
    df: pd.DataFrame,
    *,
    y_col: str = "Y",
    x_col: str = "X",
    cmax: float,
    transform: str = "odds",
    clamp: bool = True,
    clamp_eps: float = 1e-9,
    sort_by: str = "original",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct (t_n, t_{n+1}) via consecutive pairing.

    Returns:
      t_n, t_{n+1}, gec0_ordered

    Notes:
      - Default sort_by="original" preserves row order (NVM harness semantics).
        Use sort_by="gec0" only for ablation / comparison studies.
      - If clamp=True, clips to [eps, 1-eps] matching NVM harness (phi_proof_harness_v6).
      - Uses locked cmax passed in explicitly.
    """
    if df.shape[0] < 2:
        raise ValueError("Need at least 2 rows to form 1 pair.")

    y = df[y_col].astype(float).to_numpy()
    x = df[x_col].astype(float).to_numpy()
    gec0 = compute_gec0(y, x, cmax=cmax)

    if clamp:
        gec0_use = soft_clamp_gec0(gec0, upper=1.0, eps=clamp_eps)
    else:
        gec0_use = gec0

    order = np.argsort(gec0_use) if sort_by == "gec0" else np.arange(df.shape[0])
    y = y[order]
    x = x[order]
    gec0_sorted = gec0_use[order]

    # drop the last row if odd count
    n = (len(y) // 2) * 2
    y = y[:n]
    x = x[:n]
    gec0_sorted = gec0_sorted[:n]

    t_i = transform_gec0_to_t(gec0_sorted, transform=transform)

    # pair consecutively: (0,1), (2,3), ...
    y1, y2 = y[0::2], y[1::2]
    x1, x2 = x[0::2], x[1::2]
    t1, t2 = t_i[0::2], t_i[1::2]

    t_n = 0.5 * (t1 + t2)
    y_m = y1 + y2
    x_m = x1 + x2

    gec0_m = compute_gec0(y_m, x_m, cmax=cmax)
    if clamp:
        gec0_m = soft_clamp_gec0(gec0_m, upper=1.0, eps=clamp_eps)

    t_np1 = transform_gec0_to_t(gec0_m, transform=transform)

    return t_n, t_np1, gec0_sorted

# ----------------------------
# Performance-matrix utilities for spectral entropy
# ----------------------------

def build_policy_task_matrix(
    df: pd.DataFrame,
    *,
    policy_col: str = "policy_id",
    task_col: str = "task_id",
    y_col: str = "Y",
    x_col: str = "X",
    agg: str = "mean",
) -> pd.DataFrame:
    """Build a policy×task matrix with entries = aggregated raw efficiency Y/X.

    This is the object used for spectral-entropy regime coordinates (M_c).
    """
    d = df.copy()
    d["raw_eff"] = d[y_col].astype(float) / d[x_col].astype(float)
    if agg == "mean":
        m = d.pivot_table(index=policy_col, columns=task_col, values="raw_eff", aggfunc="mean")
    elif agg == "median":
        m = d.pivot_table(index=policy_col, columns=task_col, values="raw_eff", aggfunc="median")
    else:
        raise ValueError("agg must be 'mean' or 'median'")
    return m

def spectral_entropy_from_matrix(M: pd.DataFrame, eps: float = 1e-12, normalize: bool = True) -> float:
    """Spectral entropy of singular values of M (policy×task performance matrix).

    Interpretation:
      - near 0: effectively rank-1 → single dominant mode/constraint
      - higher: multiple modes contribute → constraint multiplicity / heterogeneity band

    normalize=True divides by log(r) so output is in [0,1] when rank=r.
    """
    A = M.to_numpy(dtype=float)
    # simple missing-value handling: replace NaN with column mean (or 0 if all NaN)
    col_means = np.nanmean(A, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    inds = np.where(~np.isfinite(A))
    A[inds] = np.take(col_means, inds[1])

    # SVD on centered matrix can overemphasize mean shifts; we keep raw levels here.
    # Optionally, you can z-score per column in the paper and report both.
    s = np.linalg.svd(A, full_matrices=False, compute_uv=False)
    s = np.maximum(s, 0.0)
    if s.sum() <= eps:
        return 0.0
    p = s / (s.sum() + eps)
    H = float(-(p * np.log(p + eps)).sum())
    if not normalize:
        return H
    r = int((s > eps).sum()) or 1
    return float(H / np.log(r + eps))

def stable_rank_from_matrix(M: pd.DataFrame, eps: float = 1e-12) -> float:
    """Stable rank: ||A||_F^2 / ||A||_2^2."""
    A = M.to_numpy(dtype=float)
    col_means = np.nanmean(A, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    inds = np.where(~np.isfinite(A))
    A[inds] = np.take(col_means, inds[1])
    s = np.linalg.svd(A, full_matrices=False, compute_uv=False)
    if len(s) == 0 or s[0] <= eps:
        return 0.0
    fro2 = float((s**2).sum())
    return fro2 / float(s[0] ** 2 + eps)

def effective_rank_from_matrix(M: pd.DataFrame, eps: float = 1e-12) -> float:
    """Effective rank: exp(H(p)), where p are normalized singular values."""
    A = M.to_numpy(dtype=float)
    col_means = np.nanmean(A, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    inds = np.where(~np.isfinite(A))
    A[inds] = np.take(col_means, inds[1])
    s = np.linalg.svd(A, full_matrices=False, compute_uv=False)
    s = np.maximum(s, 0.0)
    if s.sum() <= eps:
        return 0.0
    p = s / (s.sum() + eps)
    H = float(-(p * np.log(p + eps)).sum())
    return float(np.exp(H))
