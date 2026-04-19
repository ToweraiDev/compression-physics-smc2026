#!/usr/bin/env python
"""
diagnose_my_system.py — Quick regime diagnostic for any (Y, X) log.

Feed this script a CSV with columns Y (quality/outcome) and X (cost/resource),
and it tells you:
  1. Which regime your system sits in (slack / intermediate / saturated)
  2. Whether metallic structure is detectable
  3. Key parameters (S, E, k, beta, t*)

Works with any system that can emit rows (Y, X): LLM evaluations,
manufacturing logs, clinical outcomes, energy dispatch, etc.

Usage:
  # With a separate calibration file (recommended):
  python diagnose_my_system.py --data my_log.csv --calib my_calib.csv

  # Self-calibrate from the data itself (less rigorous):
  python diagnose_my_system.py --data my_log.csv

  # Specify column names if not Y and X:
  python diagnose_my_system.py --data my_log.csv --y-col score --x-col tokens

  # Group by a column (e.g., model_id) to diagnose each group separately:
  python diagnose_my_system.py --data my_log.csv --group-by model_id

Example output:
  ┌──────────────────────────────────────────────────────────────┐
  │  REGIME DIAGNOSTIC                                          │
  ├──────────────────────────────────────────────────────────────┤
  │  Rows analyzed:    1000                                     │
  │  C_max (frontier): 0.0342  (locked from calibration)        │
  │                                                             │
  │  Saturation  S  = 0.874   ██████████████████░░  INTERMEDIATE│
  │  Evidence    E  = +0.71   (metallic > null)                 │
  │  Regime          = INTERMEDIATE  [0.50, 0.90)               │
  │                                                             │
  │  Metallic fit:  k = 14.9,  β = -51.9,  t* = 9.26           │
  │  Best null:     const                                       │
  │  Verdict:       STRUCTURE DETECTED — metallic recursion     │
  │                 fits better than both null models.           │
  └──────────────────────────────────────────────────────────────┘

Part of the EEvRS Reproducibility Kit (IEEE SMC 2026).
"""
import sys
import pathlib
import argparse
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import io
# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from regime_steering.frontier import compute_gec0, lock_frontier_from_calibration, soft_clamp_gec0
from regime_steering.paper5_pairing import pair_and_merge_random_disjoint
from regime_steering.metallic_odds import fit_metallic_vs_nulls

# ── Regime boundaries ────────────────────────────────────────────────
SLACK_UPPER = 0.50
INTERMEDIATE_UPPER = 0.90

TRANSFORM = "odds"
CLAMP_EPS = 1e-9
N_RESAMPLES = 50


def regime_label(s):
    if s < SLACK_UPPER:
        return "SLACK"
    elif s < INTERMEDIATE_UPPER:
        return "INTERMEDIATE"
    else:
        return "SATURATED"


def s_bar(s, width=20):
    """ASCII progress bar for saturation."""
    filled = int(round(s * width))
    return "█" * filled + "░" * (width - filled)


def diagnose(df, cmax, y_col="Y", x_col="X", label="", cmax_source="calibration"):
    """Run full regime diagnostic on a DataFrame."""
    n = len(df)
    y = df[y_col].values.astype(float)
    x = df[x_col].values.astype(float)

    # Compute GEC0 and saturation
    gec0 = compute_gec0(y, x, cmax)
    gec0_clamped = soft_clamp_gec0(gec0, eps=CLAMP_EPS)
    S = float(np.mean(gec0_clamped))
    regime = regime_label(S)

    # Multi-resample metallic fit
    e_vals = []
    k_vals = []
    beta_vals = []
    tstar_vals = []
    best_nulls = []

    for seed in range(N_RESAMPLES):
        t_n, t_np1, _ = pair_and_merge_random_disjoint(
            df, cmax=cmax, y_col=y_col, x_col=x_col,
            transform=TRANSFORM, clamp=True, clamp_eps=CLAMP_EPS,
            rng_seed=seed,
        )
        fit = fit_metallic_vs_nulls(t_n, t_np1, transform=TRANSFORM)
        e_vals.append(fit.evidence_per_pair)
        k_vals.append(fit.k)
        beta_vals.append(fit.beta)
        if fit.t_star is not None and np.isfinite(fit.t_star):
            tstar_vals.append(fit.t_star)
        best_nulls.append(fit.best_null)

    E = float(np.mean(e_vals))
    k = float(np.mean(k_vals))
    beta = float(np.mean(beta_vals))
    tstar = float(np.mean(tstar_vals)) if tstar_vals else float("nan")
    dominant_null = max(set(best_nulls), key=best_nulls.count)

    # Verdict
    if E > 0.5:
        verdict = "STRONG STRUCTURE — metallic recursion clearly preferred."
    elif E > 0:
        verdict = "WEAK STRUCTURE — metallic slightly preferred; more data may help."
    elif E > -0.5:
        verdict = "NO STRUCTURE — null models fit as well or better."
    else:
        verdict = "NULL DOMINATED — strong evidence against metallic structure."

    # Print diagnostic
    header = f"  REGIME DIAGNOSTIC{f':  {label}' if label else ''}"
    w = max(62, len(header) + 4)
    border = "─" * w

    print(f"\n┌{border}┐")
    print(f"│{header:<{w}}│")
    print(f"├{border}┤")
    print(f"│{'':>{w}}│")
    print(f"│  Rows analyzed:    {n:<{w-21}}│")
    print(f"│  C_max (frontier): {cmax:<10.4f}  (locked from {cmax_source}){' '*(w-42-len(cmax_source))}│")
    print(f"│{'':>{w}}│")
    print(f"│  Saturation  S  = {S:.3f}   {s_bar(S)}  {regime:<{w-50}}│")
    e_sign = "+" if E >= 0 else ""
    null_note = "(metallic > null)" if E > 0 else "(null ≥ metallic)"
    print(f"│  Evidence    E  = {e_sign}{E:.2f}   {null_note:<{w-28}}│")
    print(f"│  Regime          = {regime}  [{SLACK_UPPER:.2f}, {INTERMEDIATE_UPPER:.2f}){' '*(w-40-len(regime))}│")
    print(f"│{'':>{w}}│")
    print(f"│  Metallic fit:  k = {k:.1f},  β = {beta:.1f},  t* = {tstar:.2f}{' '*(w-51)}│")
    print(f"│  Best null:     {dominant_null:<{w-18}}│")
    print(f"│  Resamples:     {N_RESAMPLES} random-disjoint pairings{' '*(w-42)}│")
    print(f"│{'':>{w}}│")
    # Word-wrap verdict
    verdict_lines = [verdict[i:i+(w-4)] for i in range(0, len(verdict), w-4)]
    print(f"│  Verdict: {verdict_lines[0]:<{w-11}}│")
    for vl in verdict_lines[1:]:
        print(f"│           {vl:<{w-11}}│")
    print(f"│{'':>{w}}│")
    print(f"└{border}┘")

    return {
        "label": label, "n": n, "cmax": cmax, "S": S, "E": E,
        "regime": regime, "k": k, "beta": beta, "t_star": tstar,
        "best_null": dominant_null,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Quick regime diagnostic for any (Y, X) log.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python diagnose_my_system.py --data eval_log.csv --calib calib.csv
  python diagnose_my_system.py --data eval_log.csv --y-col score --x-col tokens
  python diagnose_my_system.py --data eval_log.csv --group-by model_id
        """,
    )
    parser.add_argument("--data", required=True, help="Path to CSV with Y, X columns")
    parser.add_argument("--calib", default=None, help="Path to calibration CSV (for locked frontier). If omitted, frontier is computed from --data itself.")
    parser.add_argument("--y-col", default="Y", help="Column name for outcome/quality (default: Y)")
    parser.add_argument("--x-col", default="X", help="Column name for cost/resource (default: X)")
    parser.add_argument("--group-by", default=None, help="Column to group by (e.g., model_id). Runs diagnostic per group.")
    parser.add_argument("--resamples", type=int, default=50, help="Number of random-disjoint resamples (default: 50)")
    args = parser.parse_args()

    global N_RESAMPLES
    N_RESAMPLES = args.resamples

    # Load data
    df = pd.read_csv(args.data)
    print(f"\nLoaded {len(df)} rows from {args.data}")

    if args.y_col not in df.columns:
        print(f"ERROR: column '{args.y_col}' not found. Available: {list(df.columns)}")
        sys.exit(1)
    if args.x_col not in df.columns:
        print(f"ERROR: column '{args.x_col}' not found. Available: {list(df.columns)}")
        sys.exit(1)

    # Lock frontier
    if args.calib:
        calib = pd.read_csv(args.calib)
        frontier = lock_frontier_from_calibration(calib, y_col=args.y_col, x_col=args.x_col)
        cmax = frontier["__global__"].cmax
        cmax_source = f"calibration ({len(calib)} rows)"
    else:
        frontier = lock_frontier_from_calibration(df, y_col=args.y_col, x_col=args.x_col)
        cmax = frontier["__global__"].cmax
        cmax_source = "self-calibrated (same data)"
        print("  WARNING: Self-calibrating from test data. For rigorous results,")
        print("           provide a separate --calib file.")

    print(f"  Frontier C_max = {cmax:.6f}")

    # Run diagnostics
    results = []
    if args.group_by and args.group_by in df.columns:
        groups = sorted(df[args.group_by].unique())
        print(f"  Grouping by '{args.group_by}': {len(groups)} groups")
        for g in groups:
            sub = df[df[args.group_by] == g].reset_index(drop=True)
            if len(sub) < 10:
                print(f"\n  Skipping '{g}' ({len(sub)} rows — need at least 10)")
                continue
            r = diagnose(sub, cmax, y_col=args.y_col, x_col=args.x_col,
                        label=str(g), cmax_source=cmax_source)
            results.append(r)
    else:
        r = diagnose(df, cmax, y_col=args.y_col, x_col=args.x_col,
                    cmax_source=cmax_source)
        results.append(r)

    # Summary table if multiple groups
    if len(results) > 1:
        print(f"\n{'='*80}")
        print("  SUMMARY")
        print(f"{'='*80}")
        print(f"  {'Group':<25} {'n':>5}  {'S':>6}  {'E':>7}  {'Regime':<15} {'Null'}")
        print(f"  {'-'*25} {'-'*5}  {'-'*6}  {'-'*7}  {'-'*15} {'-'*6}")
        for r in results:
            e_sign = "+" if r["E"] >= 0 else ""
            print(f"  {r['label']:<25} {r['n']:>5}  {r['S']:>6.3f}  "
                  f"{e_sign}{r['E']:>6.2f}  {r['regime']:<15} {r['best_null']}")
        print()


if __name__ == "__main__":
    main()
