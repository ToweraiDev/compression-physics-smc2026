from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .frontier import compute_gec0, soft_clamp_gec0
from .slices import (
    build_policy_task_matrix,
    spectral_entropy_from_matrix,
    effective_rank_from_matrix,
    stable_rank_from_matrix,
)
from .types import CSKMetrics

def _safe_cv(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=float)
    mu = float(np.mean(x)) if x.size else 0.0
    sd = float(np.std(x)) if x.size else 0.0
    return float(sd / (abs(mu) + eps))

def compute_saturation_metrics(gec0: np.ndarray) -> Tuple[float, float, float]:
    """S proxies: mean GEC0, frac above 0.95, mean slack."""
    g = np.asarray(gec0, dtype=float)
    if g.size == 0:
        return 0.0, 0.0, 0.0
    return float(np.mean(g)), float(np.mean(g >= 0.95)), float(np.mean(1.0 - g))

def compute_constraint_multiplicity_metrics(
    df: pd.DataFrame,
    *,
    row_col: str,
    task_col: str = "task_id",
    y_col: str = "Y",
    x_col: str = "X",
    agg: str = "mean",
) -> Tuple[float, float, float]:
    """Compute M_c via spectral entropy + rank summaries.

    row_col is the 'policy axis' for the matrix. You have two IEEE-defensible options:
      (A) row_col='policy_id' over a sweep of knob settings
      (B) row_col='seed' (or replicate_id) within a single knob setting

    In the paper, be explicit which one you use for each figure.
    """
    M = build_policy_task_matrix(df, policy_col=row_col, task_col=task_col, y_col=y_col, x_col=x_col, agg=agg)
    Hs = spectral_entropy_from_matrix(M, normalize=True)
    er = effective_rank_from_matrix(M)
    sr = stable_rank_from_matrix(M)
    return float(Hs), float(er), float(sr)

def compute_heterogeneity_metrics(
    df: pd.DataFrame,
    *,
    task_col: str = "task_id",
    y_col: str = "Y",
    x_col: str = "X",
    seed_col: Optional[str] = None,
) -> Tuple[float, float]:
    """H proxies.

    H_task_cv:
      - compute mean raw efficiency per task, then coefficient of variation across tasks.

    H_within_task_var:
      - if seed_col present, compute variance across seeds within each (task), then average.
    """
    d = df.copy()
    d["raw_eff"] = d[y_col].astype(float) / d[x_col].astype(float)

    task_means = d.groupby(task_col)["raw_eff"].mean().to_numpy(dtype=float)
    H_task_cv = _safe_cv(task_means)

    if seed_col is None or seed_col not in d.columns:
        return float(H_task_cv), float("nan")

    # variance across seeds within task
    vars_ = []
    for _, sub in d.groupby(task_col):
        if sub[seed_col].nunique() < 2:
            continue
        mu_by_seed = sub.groupby(seed_col)["raw_eff"].mean().to_numpy(dtype=float)
        vars_.append(float(np.var(mu_by_seed)))
    H_within_task_var = float(np.mean(vars_)) if vars_ else float("nan")
    return float(H_task_cv), float(H_within_task_var)

def compute_noise_metrics(
    df: pd.DataFrame,
    *,
    seed_col: Optional[str] = None,
    y_col: str = "Y",
    x_col: str = "X",
) -> float:
    """E proxy: replicate variance.

    If seed_col is available, compute variance of mean raw_eff across seeds.
    """
    if seed_col is None or seed_col not in df.columns:
        return float("nan")
    d = df.copy()
    d["raw_eff"] = d[y_col].astype(float) / d[x_col].astype(float)
    mu_by_seed = d.groupby(seed_col)["raw_eff"].mean().to_numpy(dtype=float)
    if mu_by_seed.size < 2:
        return float("nan")
    return float(np.var(mu_by_seed))

def compute_recombination_metrics(
    df: pd.DataFrame,
    baseline_df: Optional[pd.DataFrame] = None,
    *,
    y_col: str = "Y",
    x_col: str = "X",
) -> Tuple[float, float]:
    """R proxies.

    R_cost_expansion:
      - total X in df divided by total X in baseline_df (if provided), else 1.0

    R_selection_gain (optional/approx):
      - mean raw_eff in df divided by mean raw_eff in baseline_df (if provided), else NaN

    Notes:
      - For best-of-N, you should log total X including all N generations + verifier overhead.
    """
    if baseline_df is None:
        return 1.0, float("nan")

    X = float(df[x_col].astype(float).sum())
    X0 = float(baseline_df[x_col].astype(float).sum())
    R_cost = float(X / X0) if X0 > 0 else float("nan")

    raw = (df[y_col].astype(float) / df[x_col].astype(float)).mean()
    raw0 = (baseline_df[y_col].astype(float) / baseline_df[x_col].astype(float)).mean()
    R_gain = float(raw / raw0) if raw0 > 0 else float("nan")
    return R_cost, R_gain

def compute_csk_metrics(
    df_slice: pd.DataFrame,
    *,
    cmax: float,
    baseline_df: Optional[pd.DataFrame] = None,
    mc_row_col: Optional[str] = None,
    task_col: str = "task_id",
    seed_col: Optional[str] = None,
    y_col: str = "Y",
    x_col: str = "X",
    disturbance_level: float = float("nan"),
) -> CSKMetrics:
    """Compute CSK operational metrics for a single slice.

    IMPORTANT:
      - Metallic fits are per-policy slices.
      - M_c may require multiple rows in a 'policy axis'. You can compute it in two ways:
          * within-policy using row_col=seed (recommended for per-policy phase maps)
          * across-policy for a sweep (row_col=policy_id) and then attach it to all policies in that sweep

    This function supports both: supply mc_row_col if you want M_c computed on df_slice.
    """
    y = df_slice[y_col].astype(float).to_numpy()
    x = df_slice[x_col].astype(float).to_numpy()
    gec0 = compute_gec0(y, x, cmax=cmax)
    # We keep unclamped for the saturation metrics, but many users prefer clamped.
    # If you clamp here, document it and keep overshoot audits elsewhere.
    S_mean, S_frac95, S_slack = compute_saturation_metrics(gec0)

    if mc_row_col is None or mc_row_col not in df_slice.columns:
        Mc_Hs, Mc_er, Mc_sr = float("nan"), float("nan"), float("nan")
    else:
        Mc_Hs, Mc_er, Mc_sr = compute_constraint_multiplicity_metrics(
            df_slice,
            row_col=mc_row_col,
            task_col=task_col,
            y_col=y_col,
            x_col=x_col,
        )

    H_task_cv, H_within_task_var = compute_heterogeneity_metrics(
        df_slice,
        task_col=task_col,
        y_col=y_col,
        x_col=x_col,
        seed_col=seed_col,
    )

    R_cost, R_gain = compute_recombination_metrics(
        df_slice,
        baseline_df=baseline_df,
        y_col=y_col,
        x_col=x_col,
    )

    E_seed_var = compute_noise_metrics(df_slice, seed_col=seed_col, y_col=y_col, x_col=x_col)

    return CSKMetrics(
        S_mean_gec0=S_mean,
        S_frac_gec0_ge_0_95=S_frac95,
        S_mean_slack=S_slack,
        Mc_spectral_entropy=Mc_Hs,
        Mc_effective_rank=Mc_er,
        Mc_stable_rank=Mc_sr,
        H_task_cv=H_task_cv,
        H_within_task_var=H_within_task_var,
        R_cost_expansion=R_cost,
        R_selection_gain=R_gain,
        E_seed_var=E_seed_var,
        E_disturbance_level=float(disturbance_level),
        notes=None,
    )
