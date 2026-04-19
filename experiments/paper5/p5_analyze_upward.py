#!/usr/bin/env python
"""
Paper 5 Upward Steering Analysis.

Compares summ baseline vs 5 upward interventions for 3 models.
Reports: S shifts, regime changes, model-level E, controllability.

Usage:
    python experiments/paper5/p5_analyze_upward.py
"""
import sys, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from regime_steering.frontier import compute_gec0, lock_frontier_from_calibration, soft_clamp_gec0
from regime_steering.paper5_pairing import pair_and_merge_random_disjoint
from regime_steering.metallic_odds import fit_metallic_vs_nulls

TRANSFORM  = "odds"
CLAMP_EPS  = 1e-9
N_PAIRINGS = 50
BASE_SEED  = 42

DATA = ROOT / "data"
OUT  = ROOT / "artifacts" / "paper5" / "upward_steering"
OUT.mkdir(parents=True, exist_ok=True)


def compute_model_level(df, cmax):
    """Compute S and E for a data block."""
    y = df["Y"].values.astype(float)
    x = df["X"].values.astype(float)
    gec0 = compute_gec0(y, x, cmax)
    gec0_c = soft_clamp_gec0(gec0, upper=1.0, eps=CLAMP_EPS)
    s_mean = float(np.mean(gec0_c))

    es, ks, betas, tstars, nulls = [], [], [], [], []
    for j in range(N_PAIRINGS):
        try:
            t_n, t_np1, _ = pair_and_merge_random_disjoint(
                df, cmax=cmax, y_col="Y", x_col="X",
                transform=TRANSFORM, clamp=True, clamp_eps=CLAMP_EPS,
                rng_seed=BASE_SEED + j,
            )
            result = fit_metallic_vs_nulls(t_n, t_np1)
            es.append(result.evidence_per_pair)
            ks.append(result.k)
            betas.append(result.beta)
            if result.t_star is not None and np.isfinite(result.t_star):
                tstars.append(result.t_star)
            nulls.append(result.best_null)
        except Exception:
            continue

    if not es:
        return None

    return {
        "n_rows": len(df),
        "S_mean": round(s_mean, 6),
        "E_mean": round(float(np.mean(es)), 6),
        "E_sd": round(float(np.std(es)), 6),
        "k_mean": round(float(np.mean(ks)), 4),
        "beta_mean": round(float(np.mean(betas)), 4),
        "t_star_mean": round(float(np.mean(tstars)), 4) if tstars else None,
        "best_null": max(set(nulls), key=nulls.count),
        "n_seeds_ok": len(es),
        "mean_Y": round(float(df["Y"].mean()), 6),
        "mean_X": round(float(df["X"].mean()), 2),
        "mean_eff": round(float((df["Y"] / df["X"]).mean()), 8),
    }


def main():
    # Load upward steering data
    df_up = pd.read_csv(DATA / "p5_wave2_summ_upward.csv")
    # Load summ baselines
    df_base = pd.read_csv(DATA / "p5_wave2_summ_with_intervention.csv")
    df_base = df_base[df_base["intervention_id"] == "baseline"]

    # Filter baselines to our 3 models
    models = df_up["model_id"].unique()
    df_base = df_base[df_base["model_id"].isin(models)]

    # Load calibration
    calib = pd.read_csv(DATA / "p5_wave2_summ_calib.csv")
    frontier_dict = lock_frontier_from_calibration(calib)
    cmax = frontier_dict["__global__"].cmax
    print(f"Summ C_max = {cmax}")
    print(f"Upward rows: {len(df_up)}")
    print(f"Baseline rows (3 models): {len(df_base)}")

    # Combine for analysis
    all_results = []

    # Baselines first
    for model_id, block in df_base.groupby("model_id"):
        block = block.reset_index(drop=True)
        res = compute_model_level(block, cmax)
        if res:
            res["model_id"] = model_id
            res["intervention_id"] = "baseline"
            all_results.append(res)

    # Upward interventions
    for (model_id, interv_id), block in df_up.groupby(["model_id", "intervention_id"]):
        block = block.reset_index(drop=True)
        res = compute_model_level(block, cmax)
        if res:
            res["model_id"] = model_id
            res["intervention_id"] = interv_id
            all_results.append(res)

    df_results = pd.DataFrame(all_results)

    # Save raw results
    df_results.to_csv(OUT / "upward_steering_results.csv", index=False)

    # ── Compute deltas vs baseline ────────────────────────────────────
    print(f"\n\n{'='*100}")
    print("UPWARD STEERING RESULTS — Summarization Domain, Local Frontier")
    print(f"{'='*100}")

    for model_id in sorted(models):
        short = model_id.split("::")[-1]
        base = df_results[(df_results["model_id"] == model_id) &
                          (df_results["intervention_id"] == "baseline")]
        if base.empty:
            continue
        s_base = base.iloc[0]["S_mean"]
        e_base = base.iloc[0]["E_mean"]
        regime_base = ("saturated" if s_base >= 0.90
                       else "intermediate" if s_base >= 0.50
                       else "slack")

        print(f"\n  {short}")
        print(f"  {'Intervention':<20} {'N':>5} {'S':>7} {'dS':>7} {'Regime':<13} "
              f"{'E':>8} {'dE':>8} {'null':>6} {'Y_mean':>8} {'X_mean':>8}")
        print(f"  {'-'*95}")
        print(f"  {'baseline':<20} {base.iloc[0]['n_rows']:>5} {s_base:>7.4f} {'--':>7} {regime_base:<13} "
              f"{e_base:>+8.4f} {'--':>8} {base.iloc[0]['best_null']:>6} "
              f"{base.iloc[0]['mean_Y']:>8.4f} {base.iloc[0]['mean_X']:>8.1f}")

        interventions = ["fewshot_1", "fewshot_3", "system_scaffolded", "max_tokens_64", "max_tokens_128"]
        for iid in interventions:
            row = df_results[(df_results["model_id"] == model_id) &
                             (df_results["intervention_id"] == iid)]
            if row.empty:
                continue
            r = row.iloc[0]
            ds = r["S_mean"] - s_base
            de = r["E_mean"] - e_base
            regime = ("saturated" if r["S_mean"] >= 0.90
                      else "intermediate" if r["S_mean"] >= 0.50
                      else "slack")
            crossed = regime != regime_base
            cross_marker = " ***" if crossed else ""

            print(f"  {iid:<20} {r['n_rows']:>5} {r['S_mean']:>7.4f} {ds:>+7.4f} "
                  f"{regime:<13} {r['E_mean']:>+8.4f} {de:>+8.4f} {r['best_null']:>6} "
                  f"{r['mean_Y']:>8.4f} {r['mean_X']:>8.1f}{cross_marker}")

    # ── Summary table: best upward knob per model ─────────────────────
    print(f"\n\n{'='*100}")
    print("SUMMARY: Best Upward Knob Per Model (largest positive dS)")
    print(f"{'='*100}")
    print(f"{'Model':<30} {'Best Knob':<20} {'S_base':>7} {'S_interv':>8} {'dS':>8} "
          f"{'Regime Change':<20} {'E_base':>8} {'E_interv':>8} {'dE':>8}")
    print("-"*100)

    for model_id in sorted(models):
        short = model_id.split("::")[-1]
        base = df_results[(df_results["model_id"] == model_id) &
                          (df_results["intervention_id"] == "baseline")]
        if base.empty:
            continue
        s_base = base.iloc[0]["S_mean"]
        e_base = base.iloc[0]["E_mean"]
        regime_base = ("saturated" if s_base >= 0.90
                       else "intermediate" if s_base >= 0.50
                       else "slack")

        interv_rows = df_results[(df_results["model_id"] == model_id) &
                                  (df_results["intervention_id"] != "baseline")]
        if interv_rows.empty:
            continue

        # Best = largest positive dS
        interv_rows = interv_rows.copy()
        interv_rows["dS"] = interv_rows["S_mean"] - s_base
        best = interv_rows.loc[interv_rows["dS"].idxmax()]

        regime_new = ("saturated" if best["S_mean"] >= 0.90
                      else "intermediate" if best["S_mean"] >= 0.50
                      else "slack")
        regime_change = f"{regime_base} -> {regime_new}" if regime_new != regime_base else f"{regime_base} (same)"

        print(f"{short:<30} {best['intervention_id']:<20} {s_base:>7.4f} {best['S_mean']:>8.4f} "
              f"{best['dS']:>+8.4f} {regime_change:<20} {e_base:>+8.4f} {best['E_mean']:>+8.4f} "
              f"{best['E_mean'] - e_base:>+8.4f}")

    print(f"\nResults saved to: {OUT}")


if __name__ == "__main__":
    main()
