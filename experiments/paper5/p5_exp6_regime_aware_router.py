from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from regime_steering.frontier import lock_frontier_from_calibration, compute_gec0
from regime_steering.io import load_log, validate_log_schema
from regime_steering.paper5_artifacts import ensure_dir, write_artifact_manifest, write_run_metadata
from regime_steering.paper5_csk import ensure_paper5_columns, regime_label_from_s
from regime_steering.paper5_pairing import fit_structure_battery


def estimate_window_state(window_df: pd.DataFrame, cmax: float, transform: str, pairings: int, pairing_seed: int) -> tuple[float, float]:
    if len(window_df) < 12:
        return float('nan'), float('nan')
    g = compute_gec0(window_df['Y'].astype(float).to_numpy(), window_df['X'].astype(float).to_numpy(), cmax=cmax)
    s_mean = float(np.mean(g)) if len(g) else float('nan')
    battery, _ = fit_structure_battery(window_df, cmax=cmax, transform=transform, pairings=min(pairings, 5), base_seed=pairing_seed)
    return s_mean, float(battery.get('E_random_mean', float('nan')))


def choose_next_temp(current_temp: float, temps: list[float], s_mean: float, e_mean: float) -> float:
    temps = sorted(temps)
    idx = temps.index(current_temp)
    if np.isfinite(s_mean) and s_mean < 0.50 and idx < len(temps) - 1:
        return temps[idx + 1]
    if np.isfinite(s_mean) and s_mean > 0.85 and idx > 0:
        return temps[idx - 1]
    if np.isfinite(e_mean) and e_mean < 0 and idx > 0:
        return temps[idx - 1]
    return current_temp


def run_router_for_group(df_group: pd.DataFrame, cmax: float, temps: list[float], block_size: int, window: int, transform: str, pairings: int, pairing_seed: int, rng: np.random.Generator) -> list[dict]:
    common_tasks = sorted(set.intersection(*[set(df_group[df_group['temperature'] == t]['task_id']) for t in temps]))
    if len(common_tasks) < block_size:
        return []
    task_order = np.array(common_tasks)
    rng.shuffle(task_order)
    chosen_rows = []
    current_temp = min(temps)
    i = 0
    while i < len(task_order):
        block_tasks = task_order[i:i + block_size]
        sub = df_group[(df_group['temperature'] == current_temp) & (df_group['task_id'].isin(block_tasks))]
        chosen_rows.extend(sub[['task_id', 'temperature', 'Y', 'X']].to_dict(orient='records'))
        w = pd.DataFrame(chosen_rows[-window:]) if chosen_rows else pd.DataFrame()
        s_mean, e_mean = estimate_window_state(w, cmax, transform, pairings, pairing_seed)
        current_temp = choose_next_temp(current_temp, temps, s_mean, e_mean)
        i += block_size
    return chosen_rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out_dir', default='artifacts/paper5/exp6')
    ap.add_argument('--transform', default='odds', choices=['odds', 'sqrt_odds', 'logit'])
    ap.add_argument('--pairings', type=int, default=9)
    ap.add_argument('--pairing_seed', type=int, default=123)
    ap.add_argument('--block_size', type=int, default=20)
    ap.add_argument('--window', type=int, default=20)
    ap.add_argument('--rng_seed', type=int, default=42)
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
    rng = np.random.default_rng(args.rng_seed)

    result_rows = []
    trace_rows = []
    group_cols = ['model_id', 'task_type', 'normalization_strategy', 'intervention_id']
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = {col: key for col, key in zip(group_cols, keys)}
        temps = sorted(pd.unique(sub['temperature']))
        if len(temps) < 2:
            continue
        router_rows = run_router_for_group(sub, cmax, temps, args.block_size, args.window, args.transform, args.pairings, args.pairing_seed, rng)
        if not router_rows:
            continue
        router_df = pd.DataFrame(router_rows)
        router_spt = float(router_df['Y'].sum() / router_df['X'].sum()) if router_df['X'].sum() > 0 else float('nan')

        fixed_scores = []
        for t in temps:
            tf = sub[sub['temperature'] == t]
            common_tasks = sorted(set(tf['task_id']))
            fixed_spt = float(tf['Y'].sum() / tf['X'].sum()) if tf['X'].sum() > 0 else float('nan')
            fixed_scores.append((t, fixed_spt))
        best_fixed_temp, best_fixed_spt = max(fixed_scores, key=lambda kv: kv[1])
        rr_parts = []
        task_ids = sorted(set(sub['task_id']))
        for j, tid in enumerate(task_ids):
            t = temps[j % len(temps)]
            rr_parts.append(sub[(sub['temperature'] == t) & (sub['task_id'] == tid)].head(1))
        rr_df = pd.concat(rr_parts, ignore_index=True) if rr_parts else pd.DataFrame(columns=['Y', 'X'])
        rr_spt = float(rr_df['Y'].sum() / rr_df['X'].sum()) if not rr_df.empty and rr_df['X'].sum() > 0 else float('nan')

        row = dict(key_map)
        row.update({
            'n_temps': int(len(temps)),
            'best_fixed_temp': float(best_fixed_temp),
            'best_fixed_spt': float(best_fixed_spt),
            'round_robin_spt': float(rr_spt),
            'router_spt': float(router_spt),
            'router_minus_best_fixed': float(router_spt - best_fixed_spt),
            'router_minus_round_robin': float(router_spt - rr_spt),
            'router_pct_lowest_temp': float(np.mean(router_df['temperature'] == min(temps))),
        })
        result_rows.append(row)
        for tr in router_rows:
            tr_row = dict(key_map)
            tr_row.update(tr)
            trace_rows.append(tr_row)

    results_path = out_dir / 'router_results.csv'
    trace_path = out_dir / 'router_trace.csv'
    pd.DataFrame(result_rows).to_csv(results_path, index=False)
    pd.DataFrame(trace_rows).to_csv(trace_path, index=False)
    write_run_metadata(out_dir, script='p5_exp6_regime_aware_router.py', args=vars(args), pairing_policy='random_disjoint_default', pairings=args.pairings, transform=args.transform)
    write_artifact_manifest(out_dir, outputs=[results_path.name, trace_path.name, 'run_metadata.json'], primary_table=results_path.name)
    print(f'Wrote {results_path}')
    print(f'Wrote {trace_path}')


if __name__ == '__main__':
    main()
