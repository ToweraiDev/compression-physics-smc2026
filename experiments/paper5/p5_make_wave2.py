"""Paper 5 Wave 2: Pipeline runner.

Chains Exp 1 -> 2 -> 3 -> (4) -> 5 -> 6 on wave 2 combined data.
Mirrors p5_make_all.py but uses wave 2 defaults.

Usage:
  python p5_make_wave2.py \\
    --log data/p5_wave2_combined.csv \\
    --calib data/p5_wave2_combined_calib.csv \\
    --best_of_n_log data/p5_wave2_summ_best_of_n.csv \\
    --out_root artifacts/paper5/wave2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper 5 Wave 2 pipeline runner")
    ap.add_argument("--log", required=True, help="Combined wave 2 log CSV")
    ap.add_argument("--calib", required=True, help="Calibration CSV")
    ap.add_argument("--best_of_n_log", default=None,
                     help="Best-of-N draw-level log CSV (enables Exp 4)")
    ap.add_argument("--out_root", default="artifacts/paper5/wave2")
    ap.add_argument("--pairings", type=int, default=25)
    ap.add_argument("--transform", default="odds",
                     choices=["odds", "sqrt_odds", "logit"])
    return ap.parse_args()


def run(cmd: list[str]) -> None:
    print(f"\n{'='*60}")
    print("Running:", " ".join(cmd))
    print("=" * 60)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    py = sys.executable

    exp1 = repo_root / "experiments" / "paper5" / "p5_exp1_full_csk_phase_map.py"
    exp2 = repo_root / "experiments" / "paper5" / "p5_exp2_regime_crossing.py"
    exp3 = repo_root / "experiments" / "paper5" / "p5_exp3_aggregation_sweep.py"
    exp4 = repo_root / "experiments" / "paper5" / "p5_exp4_best_of_n_real_calls.py"
    exp5 = repo_root / "experiments" / "paper5" / "p5_exp5_E_adds_predictive_value.py"
    exp6 = repo_root / "experiments" / "paper5" / "p5_exp6_regime_aware_router.py"

    exp1_dir = Path(args.out_root) / "exp1"
    exp2_dir = Path(args.out_root) / "exp2"
    exp3_dir = Path(args.out_root) / "exp3"
    exp5_dir = Path(args.out_root) / "exp5"
    exp6_dir = Path(args.out_root) / "exp6"

    # Exp 1: Full CSK phase-space map
    run([py, str(exp1),
         "--log", args.log,
         "--calib", args.calib,
         "--out_dir", str(exp1_dir),
         "--pairings", str(args.pairings),
         "--transform", args.transform])

    # Exp 2: Regime crossing (needs multiple intervention_ids)
    run([py, str(exp2),
         "--micro_csv", str(exp1_dir / "micro_slice_summary.csv"),
         "--out_dir", str(exp2_dir)])

    # Exp 3: Aggregation sweep
    run([py, str(exp3),
         "--log", args.log,
         "--calib", args.calib,
         "--out_dir", str(exp3_dir),
         "--pairings", str(args.pairings),
         "--transform", args.transform])

    # Exp 4: Best-of-N real calls (only if draw-level log provided)
    if args.best_of_n_log and Path(args.best_of_n_log).exists():
        exp4_dir = Path(args.out_root) / "exp4"
        run([py, str(exp4),
             "--log", args.best_of_n_log,
             "--calib", args.calib,
             "--out_dir", str(exp4_dir),
             "--pairings", str(args.pairings),
             "--transform", args.transform])
    else:
        print("\n[SKIP] Exp 4: No --best_of_n_log provided or file not found.")

    # Exp 5: E adds predictive value
    run([py, str(exp5),
         "--micro_csv", str(exp1_dir / "micro_slice_summary.csv"),
         "--out_dir", str(exp5_dir)])

    # Exp 6: Regime-aware router
    run([py, str(exp6),
         "--log", args.log,
         "--calib", args.calib,
         "--out_dir", str(exp6_dir),
         "--pairings", str(max(5, args.pairings // 3)),
         "--transform", args.transform])

    print(f"\n{'='*60}")
    print(f"Wave 2 pipeline complete. Outputs in: {args.out_root}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
