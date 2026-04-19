from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

def build_phase_space_map(
    df_points: pd.DataFrame,
    *,
    x_col: str = "S_mean_gec0",
    y_col: str = "Mc_spectral_entropy",
    value_col: str = "evidence_per_pair",
    bins_x: int = 10,
    bins_y: int = 10,
    agg: str = "median",
    min_count: int = 3,
) -> pd.DataFrame:
    """Build a 2D binned phase-space map (heatmap-ready).

    df_points is one row per policy (or per slice), with columns for:
      - x_col: saturation coordinate S
      - y_col: multiplicity coordinate M_c
      - value_col: structural evidence E (e.g., ΔAIC / n_pairs)

    Returns a DataFrame with bin centers and aggregated values.
    """
    d = df_points[[x_col, y_col, value_col]].dropna().copy()
    if d.empty:
        return pd.DataFrame(columns=["x_bin", "y_bin", "value", "count"])

    x = d[x_col].to_numpy(dtype=float)
    y = d[y_col].to_numpy(dtype=float)

    # uniform bins
    x_edges = np.linspace(float(np.min(x)), float(np.max(x)), bins_x + 1)
    y_edges = np.linspace(float(np.min(y)), float(np.max(y)), bins_y + 1)

    x_bin = np.digitize(x, x_edges, right=True) - 1
    y_bin = np.digitize(y, y_edges, right=True) - 1

    d["x_bin"] = x_bin
    d["y_bin"] = y_bin

    rows = []
    for (i, j), sub in d.groupby(["x_bin", "y_bin"]):
        if sub.shape[0] < min_count:
            continue
        if agg == "median":
            val = float(sub[value_col].median())
        elif agg == "mean":
            val = float(sub[value_col].mean())
        else:
            raise ValueError("agg must be 'median' or 'mean'")
        count = int(sub.shape[0])
        # bin centers
        xb = float(0.5 * (x_edges[i] + x_edges[i+1]))
        yb = float(0.5 * (y_edges[j] + y_edges[j+1]))
        rows.append({"x_bin": xb, "y_bin": yb, "value": val, "count": count})

    return pd.DataFrame(rows)
