#!/usr/bin/env python
"""
Model-level E computation for Paper 5.

Pools all temperatures within (model_id, intervention_id) to give ~1000 rows
per group, then runs random disjoint pairing with odds transform to compute
structural evidence E at coarser granularity than the micro-slice pipeline.

Also extracts S x temperature data for the key code figure.

Usage:
    python experiments/paper5/p5_model_level_E.py
"""
import sys, os, pathlib
import numpy as np
import pandas as pd

# ── project path setup ──────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from regime_steering.frontier import compute_gec0, lock_frontier_from_calibration
from regime_steering.paper5_pairing import pair_and_merge_random_disjoint
from regime_steering.metallic_odds import fit_metallic_vs_nulls
from regime_steering.slices import transform_gec0_to_t, soft_clamp_gec0

# ── configuration ───────────────────────────────────────────────────
TRANSFORM   = "odds"
N_PAIRINGS  = 50        # more seeds for stability at model level
BASE_SEED   = 42
CLAMP_EPS   = 1e-9

# ── data paths ──────────────────────────────────────────────────────
DATA        = ROOT / "data"
OUT_DIR     = ROOT / "artifacts" / "paper5" / "model_level_E"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "code": {
        "log":   DATA / "p5_wave2_code_with_intervention.csv",
        "calib": DATA / "p5_wave2_code_calib.csv",
        "domain": "code",
    },
    "summ": {
        "log":   DATA / "p5_wave2_summ_with_intervention.csv",
        "calib": DATA / "p5_wave2_summ_calib.csv",
        "domain": "summ",
    },
}


def compute_model_level_E(df, cmax, transform=TRANSFORM, n_pairings=N_PAIRINGS,
                          base_seed=BASE_SEED):
    """Compute E by running random disjoint pairing on the full model-level block."""
    y = df["Y"].values.astype(float)
    x = df["X"].values.astype(float)

    # compute GEC0 and S
    gec0 = compute_gec0(y, x, cmax)
    gec0_clamped = soft_clamp_gec0(gec0, upper=1.0, eps=CLAMP_EPS)
    s_mean = float(np.mean(gec0_clamped))
    s_median = float(np.median(gec0_clamped))
    s_frac_ge95 = float(np.mean(gec0_clamped >= 0.95))

    # run E across multiple random disjoint seeds
    es, ks, betas, tstars, npairs_list = [], [], [], [], []
    rmse_mets, rmse_nulls, best_nulls = [], [], []

    for j in range(n_pairings):
        seed_j = base_seed + j
        try:
            t_n, t_np1, pairs = pair_and_merge_random_disjoint(
                df, cmax=cmax, y_col="Y", x_col="X",
                transform=transform, clamp=True, clamp_eps=CLAMP_EPS,
                rng_seed=seed_j,
            )
        except Exception as exc:
            print(f"  [WARN] pairing seed {seed_j} failed: {exc}")
            continue

        result = fit_metallic_vs_nulls(t_n, t_np1)
        es.append(result.evidence_per_pair)
        ks.append(result.k)
        betas.append(result.beta)
        tstars.append(result.t_star)
        npairs_list.append(result.n_pairs)
        rmse_mets.append(result.rmse_metallic)
        rmse_nulls.append(result.rmse_best_null)
        best_nulls.append(result.best_null)

    if len(es) == 0:
        return None

    return {
        "n_rows":            len(df),
        "n_pairs_median":    int(np.median(npairs_list)),
        "S_mean":            round(s_mean, 6),
        "S_median":          round(s_median, 6),
        "S_frac_ge95":       round(s_frac_ge95, 4),
        "E_mean":            round(float(np.mean(es)), 6),
        "E_sd":              round(float(np.std(es, ddof=0)), 6),
        "E_min":             round(float(np.min(es)), 6),
        "E_max":             round(float(np.max(es)), 6),
        "k_mean":            round(float(np.mean(ks)), 6),
        "beta_mean":         round(float(np.mean(betas)), 6),
        "t_star_mean":       round(float(np.mean(tstars)), 6),
        "rmse_metallic_mean": round(float(np.mean(rmse_mets)), 6),
        "rmse_null_mean":    round(float(np.mean(rmse_nulls)), 6),
        "best_null_mode":    max(set(best_nulls), key=best_nulls.count),
        "n_seeds_ok":        len(es),
    }


def compute_S_by_temp(df, cmax):
    """Extract S per temperature for figure data."""
    rows = []
    for temp, grp in df.groupby("temperature"):
        y = grp["Y"].values.astype(float)
        x = grp["X"].values.astype(float)
        gec0 = compute_gec0(y, x, cmax)
        gec0_c = soft_clamp_gec0(gec0, upper=1.0, eps=CLAMP_EPS)
        rows.append({
            "temperature": float(temp),
            "n_rows": len(grp),
            "S_mean": round(float(np.mean(gec0_c)), 6),
            "S_median": round(float(np.median(gec0_c)), 6),
            "S_sd": round(float(np.std(gec0_c, ddof=0)), 6),
        })
    return rows


def main():
    all_model_E = []
    all_figure_data = []

    for domain_key, cfg in DATASETS.items():
        log_path = cfg["log"]
        calib_path = cfg["calib"]
        domain = cfg["domain"]

        if not log_path.exists():
            print(f"[SKIP] {log_path} not found")
            continue

        print(f"\n{'='*60}")
        print(f"Domain: {domain_key}")
        print(f"Log:    {log_path}")
        print(f"Calib:  {calib_path}")
        print(f"{'='*60}")

        df = pd.read_csv(log_path)
        calib = pd.read_csv(calib_path)
        frontier_dict = lock_frontier_from_calibration(calib)
        cmax = frontier_dict["__global__"].cmax
        print(f"C_max = {cmax}")
        print(f"Total rows: {len(df)}")

        # group by (model_id, intervention_id)
        groups = df.groupby(["model_id", "intervention_id"], dropna=False)
        print(f"Groups: {len(groups)}")

        for (model_id, interv_id), block in groups:
            label = f"{model_id} | {interv_id}"
            print(f"\n  {label}  (n={len(block)})")

            # Model-level E
            result = compute_model_level_E(block, cmax)
            if result is None:
                print(f"    [SKIP] no valid pairings")
                continue

            result["domain"] = domain
            result["model_id"] = model_id
            result["intervention_id"] = interv_id
            all_model_E.append(result)

            regime = ("saturated" if result["S_mean"] >= 0.90
                      else "intermediate" if result["S_mean"] >= 0.50
                      else "slack")

            e_sign = "+" if result["E_mean"] > 0 else "-" if result["E_mean"] < 0 else "0"
            print(f"    S={result['S_mean']:.4f}  regime={regime:<13s}  "
                  f"E={result['E_mean']:+.4f} ({e_sign}) sd={result['E_sd']:.4f}  "
                  f"n_pairs={result['n_pairs_median']}  null={result['best_null_mode']}")

            # S x temperature figure data
            temp_rows = compute_S_by_temp(block, cmax)
            for tr in temp_rows:
                tr["domain"] = domain
                tr["model_id"] = model_id
                tr["intervention_id"] = interv_id
            all_figure_data.extend(temp_rows)

    # ── save results ────────────────────────────────────────────────
    df_E = pd.DataFrame(all_model_E)
    cols_front = ["domain", "model_id", "intervention_id", "n_rows",
                  "S_mean", "S_frac_ge95", "E_mean", "E_sd", "E_min", "E_max",
                  "k_mean", "beta_mean", "t_star_mean",
                  "rmse_metallic_mean", "rmse_null_mean", "best_null_mode",
                  "n_pairs_median", "n_seeds_ok"]
    cols_out = [c for c in cols_front if c in df_E.columns]
    df_E = df_E[cols_out]
    out_E = OUT_DIR / "model_level_E_results.csv"
    df_E.to_csv(out_E, index=False)
    print(f"\n\nSaved model-level E: {out_E}")

    df_fig = pd.DataFrame(all_figure_data)
    cols_fig = ["domain", "model_id", "intervention_id", "temperature",
                "n_rows", "S_mean", "S_median", "S_sd"]
    df_fig = df_fig[[c for c in cols_fig if c in df_fig.columns]]
    out_fig = OUT_DIR / "S_by_temperature.csv"
    df_fig.to_csv(out_fig, index=False)
    print(f"Saved figure data:   {out_fig}")

    # ── summary table ───────────────────────────────────────────────
    print(f"\n\n{'='*80}")
    print("MODEL-LEVEL E SUMMARY")
    print(f"{'='*80}")
    print(f"{'Domain':<6} {'Model':<42} {'Interv':<16} {'N':>5} "
          f"{'S':>6} {'Regime':<13} {'E':>8} {'E_sd':>6} {'null':>6}")
    print("-" * 120)
    for _, row in df_E.iterrows():
        regime = ("saturated" if row["S_mean"] >= 0.90
                  else "intermediate" if row["S_mean"] >= 0.50
                  else "slack")
        print(f"{row['domain']:<6} {row['model_id']:<42} {row['intervention_id']:<16} "
              f"{row['n_rows']:>5} {row['S_mean']:>6.4f} {regime:<13} "
              f"{row['E_mean']:>+8.4f} {row['E_sd']:>6.4f} {row['best_null_mode']:>6}")


if __name__ == "__main__":
    main()
