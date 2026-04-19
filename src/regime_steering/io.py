from __future__ import annotations

from typing import Iterable, List, Optional

import pandas as pd

REQUIRED_COLUMNS = ["policy_id", "task_id", "Y", "X"]

def load_log(path: str) -> pd.DataFrame:
    """Load a CSV or Parquet log into a DataFrame."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)

def validate_log_schema(df: pd.DataFrame, required: Optional[List[str]] = None) -> None:
    required = required or REQUIRED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def ensure_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d
