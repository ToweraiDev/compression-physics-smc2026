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
from regime_steering.paper5_csk import ensure_paper5_columns, compute_block_summary, compute_micro_summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out_dir', default='artifacts/paper5/exp4')
    ap.add_argument('--transform', default='odds', choices=['odds', 'sqrt_odds', 'logit'])
    ap.add_argument('--pairings', type=int, default=25)
    ap.add_argument('--pairing_seed', type=int, default=123)
    ap.add_argument('--n_col', default='best_of_n')
    ap.add_argument('--draw_col', default='draw_id')
    ap.add_argument('--selected_col', default='selected')
    ap.add_argument('--model_col', default=None)
    ap.add_argument('--task_type_col', default=None)
    ap.add_argument('--task_type_default', default='unknown')
    ap.add_argument('--normalization_col', default=None)
    ap.add_argument('--normalization_default', default='locked_global')
    return ap.parse_args()


def build_selected_rows(df: pd.DataFrame, n_col: str, draw_col: str, selected_col: str) -> pd.DataFrame:
    d = df.copy()
    if n_col not in d.columns:
        raise ValueError(f'Missing N column: {n_col}')
    d['intervention_id'] = d[n_col].astype(str)
    key_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id', 'temperature', 'seed', 'task_id']
    out_rows = []
    for _, sub in d.groupby(key_cols, dropna=False):
        if selected_col in sub.columns and sub[selected_col].astype(bool).any():
            chosen = sub[sub[selected_col].astype(bool)].iloc[0]
        else:
            raw_eff = sub['Y'].astype(float) / sub['X'].astype(float)
            chosen = sub.iloc[int(np.nanargmax(raw_eff.to_numpy(dtype=float)))]
        row = chosen.copy()
        row['X'] = float(sub['X'].astype(float).sum())
        row['Y'] = float(chosen['Y'])
        out_rows.append(row)
    return pd.DataFrame(out_rows)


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
        intervention_col=None,
        intervention_default='baseline',
    )

    selected_df = build_selected_rows(df, n_col=args.n_col, draw_col=args.draw_col, selected_col=args.selected_col)
    cmax = lock_frontier_from_calibration(df_calib)['__global__'].cmax

    block_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id']
    micro_cols = block_cols + ['temperature']
    block_rows = []
    micro_rows = []
    for keys, block in selected_df.groupby(block_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = {col: key for col, key in zip(block_cols, keys)}
        b = dict(key_map)
        b.update(compute_block_summary(block, cmax=cmax))
        block_rows.append(b)
        for tval, micro in block.groupby('temperature', dropna=False):
            m = dict(key_map)
            m['temperature'] = float(tval)
            ms, _ = compute_micro_summary(micro, cmax=cmax, transform=args.transform, pairings=args.pairings, pairing_seed=args.pairing_seed)
            m.update(ms)
            m.update({
                'Mc_spectral_entropy': b['Mc_spectral_entropy'],
                'Mc_effective_rank': b['Mc_effective_rank'],
                'Mc_stable_rank': b['Mc_stable_rank'],
                'eps_temp': b['eps_temp'],
                'eps_seed': b['eps_seed'],
                'eps_total': b['eps_total'],
                'frac_temp': b['frac_temp'],
                'frac_seed': b['frac_seed'],
            })
            micro_rows.append(m)

    block_path = out_dir / 'best_of_n_block_summary.csv'
    micro_path = out_dir / 'best_of_n_micro_slice_summary.csv'
    pd.DataFrame(block_rows).to_csv(block_path, index=False)
    pd.DataFrame(micro_rows).to_csv(micro_path, index=False)
    write_run_metadata(out_dir, script='p5_exp4_best_of_n_real_calls.py', args=vars(args), pairing_policy='random_disjoint_default', pairings=args.pairings, transform=args.transform)
    write_artifact_manifest(out_dir, outputs=[block_path.name, micro_path.name, 'run_metadata.json'], primary_table=micro_path.name)
    print(f'Wrote {block_path}')
    print(f'Wrote {micro_path}')


if __name__ == '__main__':
    main()
