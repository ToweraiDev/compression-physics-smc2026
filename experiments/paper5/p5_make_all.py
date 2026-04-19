from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--best_of_n_log', default=None)
    ap.add_argument('--out_root', default='artifacts/paper5')
    ap.add_argument('--pairings', type=int, default=25)
    ap.add_argument('--transform', default='odds', choices=['odds', 'sqrt_odds', 'logit'])
    return ap.parse_args()


def run(cmd: list[str]) -> None:
    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    py = sys.executable

    exp1 = repo_root / 'experiments' / 'paper5' / 'p5_exp1_full_csk_phase_map.py'
    exp2 = repo_root / 'experiments' / 'paper5' / 'p5_exp2_regime_crossing.py'
    exp3 = repo_root / 'experiments' / 'paper5' / 'p5_exp3_aggregation_sweep.py'
    exp4 = repo_root / 'experiments' / 'paper5' / 'p5_exp4_best_of_n_real_calls.py'
    exp5 = repo_root / 'experiments' / 'paper5' / 'p5_exp5_E_adds_predictive_value.py'
    exp6 = repo_root / 'experiments' / 'paper5' / 'p5_exp6_regime_aware_router.py'

    exp1_dir = Path(args.out_root) / 'exp1'
    exp2_dir = Path(args.out_root) / 'exp2'
    exp3_dir = Path(args.out_root) / 'exp3'
    exp5_dir = Path(args.out_root) / 'exp5'
    exp6_dir = Path(args.out_root) / 'exp6'

    run([py, str(exp1), '--log', args.log, '--calib', args.calib, '--out_dir', str(exp1_dir), '--pairings', str(args.pairings), '--transform', args.transform])
    run([py, str(exp2), '--micro_csv', str(exp1_dir / 'micro_slice_summary.csv'), '--out_dir', str(exp2_dir)])
    run([py, str(exp3), '--log', args.log, '--calib', args.calib, '--out_dir', str(exp3_dir), '--pairings', str(args.pairings), '--transform', args.transform])
    if args.best_of_n_log:
        exp4_dir = Path(args.out_root) / 'exp4'
        run([py, str(exp4), '--log', args.best_of_n_log, '--calib', args.calib, '--out_dir', str(exp4_dir), '--pairings', str(args.pairings), '--transform', args.transform])
    run([py, str(exp5), '--micro_csv', str(exp1_dir / 'micro_slice_summary.csv'), '--out_dir', str(exp5_dir)])
    run([py, str(exp6), '--log', args.log, '--calib', args.calib, '--out_dir', str(exp6_dir), '--pairings', str(max(5, args.pairings // 3)), '--transform', args.transform])


if __name__ == '__main__':
    main()
