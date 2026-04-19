from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from regime_steering.frontier import lock_frontier_from_calibration
from regime_steering.io import load_log, validate_log_schema
from regime_steering.paper5_artifacts import ensure_dir, write_artifact_manifest, write_run_metadata
from regime_steering.paper5_csk import ensure_paper5_columns, compute_block_summary, compute_micro_summary
from regime_steering.phase_space import build_phase_space_map


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out_dir', default='artifacts/paper5/exp1')
    ap.add_argument('--transform', default='odds', choices=['odds', 'sqrt_odds', 'logit'])
    ap.add_argument('--pairings', type=int, default=25)
    ap.add_argument('--pairing_seed', type=int, default=123)
    ap.add_argument('--permutations', type=int, default=0)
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

    fs = lock_frontier_from_calibration(df_calib)
    cmax = fs['__global__'].cmax

    block_rows = []
    micro_rows = []
    fit_rows = []

    block_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id']
    micro_cols = block_cols + ['temperature']

    for keys, block in df.groupby(block_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = {col: key for col, key in zip(block_cols, keys)}
        block_row = dict(key_map)
        block_row.update(compute_block_summary(block, cmax=cmax))
        block_rows.append(block_row)

        for tval, micro in block.groupby('temperature', dropna=False):
            micro_row = dict(key_map)
            micro_row['temperature'] = float(tval)
            ms, fit_df = compute_micro_summary(
                micro,
                cmax=cmax,
                transform=args.transform,
                pairings=args.pairings,
                pairing_seed=args.pairing_seed,
                permutations=args.permutations,
            )
            micro_row.update(ms)
            micro_row.update({
                'Mc_spectral_entropy': block_row['Mc_spectral_entropy'],
                'Mc_effective_rank': block_row['Mc_effective_rank'],
                'Mc_stable_rank': block_row['Mc_stable_rank'],
                'eps_temp': block_row['eps_temp'],
                'eps_seed': block_row['eps_seed'],
                'eps_total': block_row['eps_total'],
                'frac_temp': block_row['frac_temp'],
                'frac_seed': block_row['frac_seed'],
            })
            micro_rows.append(micro_row)
            if not fit_df.empty:
                for _, fit_row in fit_df.iterrows():
                    row = dict(key_map)
                    row['temperature'] = float(tval)
                    row.update(fit_row.to_dict())
                    fit_rows.append(row)

    block_df = pd.DataFrame(block_rows)
    micro_df = pd.DataFrame(micro_rows)
    fit_df = pd.DataFrame(fit_rows)

    phase_df = build_phase_space_map(
        micro_df,
        x_col='S_mean_gec0',
        y_col='Mc_spectral_entropy',
        value_col='E_random_mean',
        bins_x=10,
        bins_y=10,
        agg='median',
        min_count=1,
    ) if not micro_df.empty else pd.DataFrame()

    block_path = out_dir / 'block_slice_summary.csv'
    micro_path = out_dir / 'micro_slice_summary.csv'
    fit_path = out_dir / 'fit_variants_long.csv'
    phase_path = out_dir / 'phase_space_map.csv'

    block_df.to_csv(block_path, index=False)
    micro_df.to_csv(micro_path, index=False)
    fit_df.to_csv(fit_path, index=False)
    phase_df.to_csv(phase_path, index=False)

    write_run_metadata(
        out_dir,
        script='p5_exp1_full_csk_phase_map.py',
        args=vars(args),
        pairing_policy='random_disjoint_default',
        pairings=args.pairings,
        transform=args.transform,
        frontier_mode='locked_global_calibration_max',
    )
    write_artifact_manifest(
        out_dir,
        outputs=[block_path.name, micro_path.name, fit_path.name, phase_path.name, 'run_metadata.json'],
        primary_table=micro_path.name,
    )

    print(f'Wrote {block_path}')
    print(f'Wrote {micro_path}')
    print(f'Wrote {fit_path}')
    print(f'Wrote {phase_path}')


if __name__ == '__main__':
    main()
