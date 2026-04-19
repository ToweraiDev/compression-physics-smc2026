from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple, Optional

import numpy as np
import pandas as pd

from .types import FrontierSpec

def compute_gec0(y: np.ndarray, x: np.ndarray, cmax: float) -> np.ndarray:
    """Compute GEC0 = (Y/X) / C_max, vectorized.

    Assumes:
      - y >= 0, x > 0, cmax > 0

    Returns:
      - array of GEC0 values (may exceed 1.0 if test policy exceeds locked frontier)
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        raise ValueError("X must be strictly positive for all rows.")
    if not (cmax > 0):
        raise ValueError("C_max must be > 0.")
    return (y / x) / float(cmax)

def lock_frontier_from_calibration(
    df_calib: pd.DataFrame,
    y_col: str = "Y",
    x_col: str = "X",
    domain_col: Optional[str] = None,
    name: str = "locked_calibration",
) -> dict:
    """Compute a *locked* C_max from an out-of-sample calibration set.

    If domain_col is provided, returns a dict mapping domain -> FrontierSpec.
    Otherwise, returns {"__global__": FrontierSpec(...)}.

    Recommendation for IEEE defensibility:
      - df_calib should be disjoint from all data used for model comparison and plots
      - compute C_max as the maximum observed raw efficiency (Y/X) in calibration
    """
    df = df_calib.copy()
    df["raw_eff"] = df[y_col].astype(float) / df[x_col].astype(float)
    if domain_col is None:
        cmax = float(df["raw_eff"].max())
        return {"__global__": FrontierSpec(name=name, cmax=cmax, source="max(Y/X) on calibration set")}
    out = {}
    for dom, sub in df.groupby(domain_col):
        cmax = float(sub["raw_eff"].max())
        out[str(dom)] = FrontierSpec(name=f"{name}:{dom}", cmax=cmax, source=f"max(Y/X) on calibration set for domain={dom}")
    return out

def audit_frontier_overshoot(gec0: np.ndarray, tol: float = 1e-9) -> dict:
    """Audit overshoots above 1.0 when using a locked C_max.

    Returns summary stats used for receipts / reporting.

    We *do not* silently clamp here. The audit is separate from any policy choice.
    """
    gec0 = np.asarray(gec0, dtype=float)
    overs = gec0[gec0 > 1.0 + tol]
    return {
        "n": int(gec0.size),
        "n_overs": int(overs.size),
        "max_overs": float(overs.max()) if overs.size else 0.0,
        "mean_overs": float(overs.mean()) if overs.size else 0.0,
        "pct_overs": float(overs.size / gec0.size) if gec0.size else 0.0,
    }

def soft_clamp_gec0(gec0: np.ndarray, upper: float = 1.0, eps: float = 1e-9) -> np.ndarray:
    """Clamp GEC0 into [eps, upper - eps].

    Matches NVM harness semantics (phi_proof_harness_v6):
      - Lower bound eps (not 0) keeps odds/logit finite
      - Upper bound (1-eps) keeps odds/logit finite
    Always report the overshoot audit separately.
    """
    g = np.asarray(gec0, dtype=float)
    g = np.clip(g, eps, upper - eps)
    return g
