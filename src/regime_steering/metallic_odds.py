from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from .types import FitResult

def _aic_gaussian(rss: float, n: int, p: int, eps: float = 1e-12) -> float:
    """AIC for least squares under Gaussian noise, up to an additive constant."""
    rss = max(float(rss), eps)
    n = int(n)
    return n * np.log(rss / n) + 2 * p

def _fit_ls(y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, float]:
    """Least squares fit: returns params and RSS."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    params, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ params
    rss = float((resid**2).sum())
    return params, rss

def fit_metallic_vs_nulls(
    t_n: np.ndarray,
    t_np1: np.ndarray,
    *,
    transform: str = "odds",
    permutations: int = 0,
    rng_seed: int = 0,
) -> FitResult:
    """Fit metallic map and two nulls on (t_n, t_{n+1}) transitions.

    Models:
      - metallic: t_{n+1} = k + beta / t_n
      - const null: t_{n+1} = alpha0
      - slope null: t_{n+1} = alpha1 * t_n

    Returns:
      FitResult with AIC comparison and evidence normalization.

    permutations>0 runs a simple permutation test by shuffling t_{n+1}.
    """
    t_n = np.asarray(t_n, dtype=float)
    t_np1 = np.asarray(t_np1, dtype=float)
    if t_n.shape != t_np1.shape:
        raise ValueError("t_n and t_np1 must have same shape.")
    n = int(t_n.size)
    if n < 5:
        raise ValueError("Need at least 5 pairs for stable AIC comparisons.")

    # Metallic regression on [1, 1/t]
    X_met = np.column_stack([np.ones(n), 1.0 / t_n])
    (k, beta), rss_met = _fit_ls(t_np1, X_met)
    aic_met = _aic_gaussian(rss_met, n=n, p=2)
    rmse_met = float(np.sqrt(rss_met / n))

    # Constant null
    X_c = np.ones((n, 1))
    (alpha0,), rss_c = _fit_ls(t_np1, X_c)
    aic_c = _aic_gaussian(rss_c, n=n, p=1)
    rmse_c = float(np.sqrt(rss_c / n))

    # Slope null (through origin by definition in your papers)
    X_s = t_n.reshape(-1, 1)
    (alpha1,), rss_s = _fit_ls(t_np1, X_s)
    aic_s = _aic_gaussian(rss_s, n=n, p=1)
    rmse_s = float(np.sqrt(rss_s / n))

    # Best null
    if aic_c <= aic_s:
        best_null = "const"
        aic_best = aic_c
        rmse_best = rmse_c
    else:
        best_null = "slope"
        aic_best = aic_s
        rmse_best = rmse_s

    delta_aic = float(aic_best - aic_met)
    evidence_per_pair = float(delta_aic / n)

    # Fixed point t*
    disc = float(k**2 + 4.0 * beta)
    if disc >= 0:
        t_star = float(0.5 * (k + np.sqrt(disc)))
    else:
        t_star = float("nan")

    out = FitResult(
        n_rows=2 * n,
        n_pairs=n,
        transform=str(transform),
        k=float(k),
        beta=float(beta),
        t_star=t_star,
        aic_metallic=float(aic_met),
        aic_null_const=float(aic_c),
        aic_null_slope=float(aic_s),
        delta_aic_vs_best_null=delta_aic,
        evidence_per_pair=evidence_per_pair,
        rmse_metallic=rmse_met,
        rmse_best_null=rmse_best,
        best_null=best_null,
        p_perm=None,
        notes=None,
    )

    if permutations and permutations > 0:
        rng = np.random.default_rng(int(rng_seed))
        deltas = []
        y = t_np1.copy()
        for _ in range(int(permutations)):
            rng.shuffle(y)
            (k_p, beta_p), rss_met_p = _fit_ls(y, X_met)
            aic_met_p = _aic_gaussian(rss_met_p, n=n, p=2)
            # recompute best-null AIC under the same shuffle
            (alpha0_p,), rss_c_p = _fit_ls(y, X_c)
            aic_c_p = _aic_gaussian(rss_c_p, n=n, p=1)
            (alpha1_p,), rss_s_p = _fit_ls(y, X_s)
            aic_s_p = _aic_gaussian(rss_s_p, n=n, p=1)
            aic_best_p = min(aic_c_p, aic_s_p)
            deltas.append(float(aic_best_p - aic_met_p))
        deltas = np.asarray(deltas)
        # p-value: fraction of permuted deltas >= observed delta (one-sided)
        p_perm = float((np.sum(deltas >= delta_aic) + 1) / (len(deltas) + 1))
        out = replace(out, p_perm=p_perm)

    return out
