from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from regime_steering.paper5_artifacts import ensure_dir, write_artifact_manifest, write_run_metadata
from regime_steering.paper5_csk import summarise_groups


def _cv_r2(x: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # Drop rows with non-finite values before fitting
    finite_mask = np.isfinite(x) & np.isfinite(y)
    x = x[finite_mask]
    y = y[finite_mask]
    n = len(y)
    if n < 4:
        return float('nan')
    idx = np.arange(n)
    folds = min(folds, n)
    splits = np.array_split(idx, folds)
    preds = np.full(n, np.nan)
    for test in splits:
        train = np.setdiff1d(idx, test)
        Xtr = np.column_stack([np.ones(len(train)), x[train]])
        try:
            coef, *_ = np.linalg.lstsq(Xtr, y[train], rcond=None)
        except np.linalg.LinAlgError:
            continue
        Xte = np.column_stack([np.ones(len(test)), x[test]])
        preds[test] = Xte @ coef
    mask = np.isfinite(preds) & np.isfinite(y)
    if mask.sum() < 3:
        return float('nan')
    ss_res = float(np.sum((y[mask] - preds[mask]) ** 2))
    ss_tot = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--micro_csv', required=True)
    ap.add_argument('--out_dir', default='artifacts/paper5/exp5')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    micro = pd.read_csv(args.micro_csv)

    group_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id']
    ctrl = summarise_groups(micro, group_cols=group_cols)

    merged = ctrl.merge(
        micro.groupby(group_cols, dropna=False).agg({
            'E_random_mean': 'mean',
            'E_random_sd': 'mean',
            'Mc_spectral_entropy': 'mean',
            'H_task_cv': 'mean',
            'frac_temp': 'mean',
            'S_mean_gec0': 'mean',
        }).reset_index(),
        on=group_cols,
        how='left',
    )

    mid = merged[(merged['S_mean_gec0'] >= 0.5) & (merged['S_mean_gec0'] <= 0.85)].copy()
    if mid.empty:
        inter = pd.DataFrame(columns=['comparison', 'value'])
        abl = pd.DataFrame(columns=['model', 'cv_r2'])
    else:
        med = float(mid['E_random_mean'].median())
        high = mid[mid['E_random_mean'] >= med]
        low = mid[mid['E_random_mean'] < med]
        inter = pd.DataFrame([
            {'comparison': 'n_intermediate', 'value': float(len(mid))},
            {'comparison': 'ctrl_gain_noise_mean_highE', 'value': float(high['ctrl_gain_noise_mean'].mean()) if not high.empty else float('nan')},
            {'comparison': 'ctrl_gain_noise_mean_lowE', 'value': float(low['ctrl_gain_noise_mean'].mean()) if not low.empty else float('nan')},
            {'comparison': 'ctrl_r2_highE', 'value': float(high['ctrl_r2'].mean()) if not high.empty else float('nan')},
            {'comparison': 'ctrl_r2_lowE', 'value': float(low['ctrl_r2'].mean()) if not low.empty else float('nan')},
        ])

        y = mid['ctrl_gain_noise_mean'].to_numpy(dtype=float)
        x_csk = mid[['Mc_spectral_entropy', 'H_task_cv', 'frac_temp']].mean(axis=1).to_numpy(dtype=float)
        x_csk_e = (mid[['Mc_spectral_entropy', 'H_task_cv', 'frac_temp']].mean(axis=1) + mid['E_random_mean']).to_numpy(dtype=float)
        abl = pd.DataFrame([
            {'model': 'CSK_proxy_only', 'cv_r2': _cv_r2(x_csk, y)},
            {'model': 'CSK_proxy_plus_E', 'cv_r2': _cv_r2(x_csk_e, y)},
        ])

    inter_path = out_dir / 'intermediate_band_comparison.csv'
    abl_path = out_dir / 'E_value_ablation.csv'
    inter.to_csv(inter_path, index=False)
    abl.to_csv(abl_path, index=False)
    write_run_metadata(out_dir, script='p5_exp5_E_adds_predictive_value.py', args=vars(args))
    write_artifact_manifest(out_dir, outputs=[inter_path.name, abl_path.name, 'run_metadata.json'], primary_table=inter_path.name)
    print(f'Wrote {inter_path}')
    print(f'Wrote {abl_path}')


if __name__ == '__main__':
    main()
