"""Paper 5 Wave 2: Post-collection adapter.

Reads raw wave 2 CSVs, applies per-task Cmax normalization,
and produces a combined kit-format CSV ready for the Paper 5 pipeline.

Key difference from wave 1 adapter (adapt_real_data.py):
  - Preserves true seed indices (does NOT remap seed = temperature index)
  - Handles multiple intervention_ids
  - Handles draw-level Best-of-N rows

Usage:
  python p5_adapt_wave2.py --raw_dir data --out_dir data
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def apply_per_task_cmax_normalization(df: pd.DataFrame, gec0_cap: float = 0.95) -> pd.DataFrame:
    """Normalize Y by per-task Cmax, matching adapt_real_data.py logic.

    Per-task Cmax = max(Y/X) across ALL interventions, seeds, and draws
    for a given task_id. This ensures the frontier is a property of the
    task, not the intervention.

    After normalization, GEC0 = Y/X ranges in [0, gec0_cap].
    """
    df = df.copy()

    # Filter out pure failures (Y=0)
    df = df[df["Y"] > 0].copy()

    # Compute per-task Cmax = max(Y/X) across the whole dataset
    df["raw_eff"] = df["Y"].astype(float) / df["X"].astype(float)
    task_cmax = df.groupby("task_id")["raw_eff"].max().rename("cmax_task")
    df = df.merge(task_cmax, on="task_id", how="left")

    # Guard against zero/NaN Cmax
    df["cmax_task"] = df["cmax_task"].replace(0, np.nan)
    df = df.dropna(subset=["cmax_task"])

    # Normalize: Y_norm = Y / cmax_task
    df["Y_norm"] = df["Y"].astype(float) / df["cmax_task"]

    # Clip to cap: ensure GEC0 = Y_norm/X <= gec0_cap
    df["Y_norm"] = np.minimum(df["Y_norm"], gec0_cap * df["X"].astype(float))

    # Replace Y with normalized
    df["Y"] = df["Y_norm"].round(6)
    df["normalization_strategy"] = "per_task"

    df = df.drop(columns=["raw_eff", "cmax_task", "Y_norm"], errors="ignore")
    return df.reset_index(drop=True)


def build_calibration() -> pd.DataFrame:
    """Oracle calibration rows: Cmax_global = 1.0.

    Same as adapt_real_data.py::build_calibration_normalized() but
    with Paper 5 columns added.
    """
    rows = []
    for i in range(20):
        x_val = 10.0 + i * 5.0
        rows.append({
            "policy_id": "oracle",
            "task_id": f"calib_{i:03d}",
            "seed": 0,
            "Y": x_val,      # Y/X = 1.0 => Cmax = 1.0
            "X": x_val,
            "temperature": 0.0,
            "max_tokens": 256,
            "best_of_n": 1,
            "task_type": "all",
            "model_id": "oracle",
            "intervention_id": "baseline",
        })
    return pd.DataFrame(rows)


def remap_task_type_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure task_type uses kit labels (summary -> summ, code -> code)."""
    df = df.copy()
    if "task_type" in df.columns:
        df["task_type"] = df["task_type"].replace({
            "summary": "summ",
            "summarization": "summ",
            "qa_exact": "qa",
        })
    return df


def merge_wave2_files(raw_dir: str) -> pd.DataFrame:
    """Find and concatenate all p5_wave2_*.csv files in raw_dir."""
    parts = []
    raw_path = Path(raw_dir)
    for f in sorted(raw_path.glob("p5_wave2_*.csv")):
        # Skip raw output sidecars and the combined file itself
        if f.suffix != ".csv" or "_raw" in f.stem or "combined" in f.stem or "calib" in f.stem:
            continue
        print(f"  Loading {f.name}...")
        df = pd.read_csv(f)
        print(f"    {len(df)} rows, interventions: {df.get('intervention_id', pd.Series()).unique()}")
        parts.append(df)

    if not parts:
        raise FileNotFoundError(f"No p5_wave2_*.csv files found in {raw_dir}")

    combined = pd.concat(parts, ignore_index=True)
    # Remove duplicates (from overlapping runs or reruns)
    key_cols = ["policy_id", "task_id", "seed", "temperature", "intervention_id", "draw_id"]
    key_cols = [c for c in key_cols if c in combined.columns]
    before = len(combined)
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    after = len(combined)
    if before != after:
        print(f"  Removed {before - after} duplicate rows")

    return combined


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper 5 Wave 2 adapter")
    ap.add_argument("--raw_dir", default="data",
                     help="Directory containing p5_wave2_*.csv files")
    ap.add_argument("--out_dir", default="data",
                     help="Output directory for combined + calibration files")
    ap.add_argument("--gec0_cap", type=float, default=0.95)
    ap.add_argument("--skip_normalization", action="store_true",
                     help="Skip per-task Cmax normalization (data already normalized)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Paper 5 Wave 2 Adapter")
    print("=" * 60)

    # 1. Merge all wave 2 CSVs
    print("\n1. Merging wave 2 files...")
    combined = merge_wave2_files(args.raw_dir)
    print(f"   Combined: {len(combined)} rows")
    print(f"   Models: {combined['policy_id'].nunique() if 'policy_id' in combined.columns else '?'}")
    print(f"   Tasks: {combined['task_id'].nunique() if 'task_id' in combined.columns else '?'}")
    if "intervention_id" in combined.columns:
        print(f"   Interventions: {sorted(combined['intervention_id'].unique())}")
    if "task_type" in combined.columns:
        print(f"   Task types: {sorted(combined['task_type'].unique())}")

    # 2. Remap task type labels
    combined = remap_task_type_labels(combined)

    # 3. Normalize
    if not args.skip_normalization:
        print("\n2. Applying per-task Cmax normalization...")
        before = len(combined)
        combined = apply_per_task_cmax_normalization(combined, gec0_cap=args.gec0_cap)
        print(f"   {before} -> {len(combined)} rows (dropped Y=0 failures)")
    else:
        print("\n2. Skipping normalization (--skip_normalization)")

    # 4. Ensure model_id matches policy_id
    if "model_id" not in combined.columns and "policy_id" in combined.columns:
        combined["model_id"] = combined["policy_id"]

    # 5. Write combined output
    out_path = os.path.join(args.out_dir, "p5_wave2_combined.csv")
    combined.to_csv(out_path, index=False)
    print(f"\n3. Wrote {out_path} ({len(combined)} rows)")

    # 6. Write calibration
    calib = build_calibration()
    calib_path = os.path.join(args.out_dir, "p5_wave2_combined_calib.csv")
    calib.to_csv(calib_path, index=False)
    print(f"   Wrote {calib_path} ({len(calib)} rows)")

    # 7. Summary stats
    if "task_type" in combined.columns:
        print("\n4. Summary per task type:")
        for tt, grp in combined.groupby("task_type"):
            n_models = grp["policy_id"].nunique()
            n_tasks = grp["task_id"].nunique()
            n_seeds = grp["seed"].nunique() if "seed" in grp.columns else 0
            gec0 = grp["Y"].astype(float) / grp["X"].astype(float)
            print(f"   {tt}: {len(grp)} rows, {n_models} models, "
                  f"{n_tasks} tasks, {n_seeds} seeds, "
                  f"GEC0 mean={gec0.mean():.3f}")

    if "intervention_id" in combined.columns:
        print("\n5. Summary per intervention:")
        for iid, grp in combined.groupby("intervention_id"):
            print(f"   {iid}: {len(grp)} rows")

    print(f"\nDone. Ready for: python p5_make_wave2.py --log {out_path} --calib {calib_path}")


if __name__ == "__main__":
    main()
