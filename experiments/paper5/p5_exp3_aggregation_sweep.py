from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from regime_steering.frontier import lock_frontier_from_calibration
from regime_steering.io import load_log, validate_log_schema
from regime_steering.paper5_artifacts import ensure_dir, write_artifact_manifest, write_run_metadata
from regime_steering.paper5_csk import ensure_paper5_columns
from regime_steering.paper5_pairing import fit_structure_battery


def aggregate_rows_in_order(df: pd.DataFrame, k: int) -> pd.DataFrame:
    if k <= 1:
        return df.copy().reset_index(drop=True)
    d = df.reset_index(drop=True).copy()
    n = (len(d) // k) * k
    d = d.iloc[:n].copy()
    if d.empty:
        return d
    d['_agg_bin'] = np.arange(len(d)) // k
    keep = []
    for _, sub in d.groupby('_agg_bin', sort=True):
        row = sub.iloc[0].copy()
        row['Y'] = float(sub['Y'].astype(float).sum())
        row['X'] = float(sub['X'].astype(float).sum())
        keep.append(row)
    out = pd.DataFrame(keep)
    out = out.drop(columns=['_agg_bin'], errors='ignore')
    return out.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out_dir', default='artifacts/paper5/exp3')
    ap.add_argument('--Ks', nargs='+', type=int, default=[1, 2, 5, 10])
    ap.add_argument('--transform', default='odds', choices=['odds', 'sqrt_odds', 'logit'])
    ap.add_argument('--pairings', type=int, default=25)
    ap.add_argument('--pairing_seed', type=int, default=123)
    ap.add_argument('--model_col', default=None)
    ap.add_argument('--task_type_col', default=None)
    ap.add_argument('--task_type_default', default='unknown')
    ap.add_argument('--normalization_col', default=None)
    ap.add_argument('--normalization_default', default='locked_global')
    ap.add_argument('--intervention_col', default=None)
    ap.add_argument('--intervention_default', default='baseline')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    df = load_log(args.log)
    df_calib = load_log(args.calib)
    validate_log_schema(df)
    validate_log_schema(df_calib)
    df = ensure_paper5_columns(
        df,
        model_col=args.model_col,
        task_type_col=args.task_type_col,
        task_type_default=args.task_type_default,
        normalization_col=args.normalization_col,
        normalization_default=args.normalization_default,
        intervention_col=args.intervention_col,
        intervention_default=args.intervention_default,
    )
    cmax = lock_frontier_from_calibration(df_calib)['__global__'].cmax

    micro_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id', 'temperature']
    rows = []
    for keys, sub in df.groupby(micro_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = {col: key for col, key in zip(micro_cols, keys)}
        for k in args.Ks:
            agg = aggregate_rows_in_order(sub, int(k))
            if len(agg) < 10:
                continue
            battery, _ = fit_structure_battery(
                agg,
                cmax=cmax,
                transform=args.transform,
                pairings=args.pairings,
                base_seed=args.pairing_seed,
            )
            row = dict(key_map)
            row['K'] = int(k)
            row['n_rows_after_agg'] = int(len(agg))
            row.update(battery)
            rows.append(row)

    out_path = out_dir / 'aggregation_sweep.csv'
    pd.DataFrame(rows).to_csv(out_path, index=False)
    write_run_metadata(out_dir, script='p5_exp3_aggregation_sweep.py', args=vars(args), pairing_policy='random_disjoint_default', pairings=args.pairings, transform=args.transform)
    write_artifact_manifest(out_dir, outputs=[out_path.name, 'run_metadata.json'], primary_table=out_path.name)
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
