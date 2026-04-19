from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from regime_steering.paper5_artifacts import ensure_dir, write_artifact_manifest, write_run_metadata
from regime_steering.paper5_csk import regime_label_from_s, summarise_groups


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--micro_csv', required=True)
    ap.add_argument('--out_dir', default='artifacts/paper5/exp2')
    ap.add_argument('--baseline_intervention', default=None)
    ap.add_argument('--target_intervention', default=None)
    return ap.parse_args()


def _pick_pair(interventions: list[str], baseline: str | None, target: str | None) -> tuple[str, str] | None:
    ints = sorted(map(str, interventions))
    if baseline is not None and target is not None:
        if baseline in ints and target in ints:
            return baseline, target
        return None
    if len(ints) < 2:
        return None
    return ints[0], ints[1]


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    micro = pd.read_csv(args.micro_csv)

    group_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id']
    ctrl = summarise_groups(micro, group_cols=group_cols)

    compare_rows = []
    compare_group_cols = ['model_id', 'task_type', 'normalization_strategy']
    for keys, sub in ctrl.groupby(compare_group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        interventions = list(map(str, sub['intervention_id'].tolist()))
        pair = _pick_pair(interventions, args.baseline_intervention, args.target_intervention)
        if pair is None:
            continue
        baseline_id, target_id = pair
        base = sub[sub['intervention_id'].astype(str) == str(baseline_id)]
        targ = sub[sub['intervention_id'].astype(str) == str(target_id)]
        if base.empty or targ.empty:
            continue
        b = base.iloc[0]
        t = targ.iloc[0]
        row = {col: key for col, key in zip(compare_group_cols, keys)}
        row.update({
            'baseline_intervention': baseline_id,
            'target_intervention': target_id,
            'baseline_S_mean_gec0_group': float(b['S_mean_gec0_group']),
            'target_S_mean_gec0_group': float(t['S_mean_gec0_group']),
            'baseline_regime': regime_label_from_s(float(b['S_mean_gec0_group'])),
            'target_regime': regime_label_from_s(float(t['S_mean_gec0_group'])),
            'baseline_ctrl_gain_noise_mean': float(b['ctrl_gain_noise_mean']),
            'target_ctrl_gain_noise_mean': float(t['ctrl_gain_noise_mean']),
            'baseline_ctrl_gain_noise_max': float(b['ctrl_gain_noise_max']),
            'target_ctrl_gain_noise_max': float(t['ctrl_gain_noise_max']),
            'baseline_ctrl_r2': float(b['ctrl_r2']),
            'target_ctrl_r2': float(t['ctrl_r2']),
            'baseline_ctrl_slope': float(b['ctrl_slope']),
            'target_ctrl_slope': float(t['ctrl_slope']),
            'ctrl_gain_noise_amplification': float(t['ctrl_gain_noise_mean'] / b['ctrl_gain_noise_mean']) if np.isfinite(b['ctrl_gain_noise_mean']) and b['ctrl_gain_noise_mean'] not in (0, np.nan) else float('nan'),
            'delta_S_mean_gec0_group': float(t['S_mean_gec0_group'] - b['S_mean_gec0_group']),
            'delta_ctrl_gain_noise_mean': float(t['ctrl_gain_noise_mean'] - b['ctrl_gain_noise_mean']),
            'delta_ctrl_r2': float(t['ctrl_r2'] - b['ctrl_r2']),
            'crossed_into_intermediate': bool((b['S_mean_gec0_group'] < 0.5 or b['S_mean_gec0_group'] > 0.85) and (0.5 <= t['S_mean_gec0_group'] <= 0.85)),
        })
        compare_rows.append(row)

    ctrl_path = out_dir / 'controllability_metrics.csv'
    cross_path = out_dir / 'regime_crossing_summary.csv'
    ctrl.to_csv(ctrl_path, index=False)
    pd.DataFrame(compare_rows).to_csv(cross_path, index=False)

    write_run_metadata(
        out_dir,
        script='p5_exp2_regime_crossing.py',
        args=vars(args),
        pairing_policy='inherited_from_micro_csv',
    )
    write_artifact_manifest(
        out_dir,
        outputs=[ctrl_path.name, cross_path.name, 'run_metadata.json'],
        primary_table=cross_path.name,
    )
    print(f'Wrote {ctrl_path}')
    print(f'Wrote {cross_path}')


if __name__ == '__main__':
    main()
