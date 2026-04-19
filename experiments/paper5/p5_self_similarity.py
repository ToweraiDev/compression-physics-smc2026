#!/usr/bin/env python
"""
Paper 5 Self-Similarity Test: Scale-invariant regime nesting.

Tests whether the CSK regime structure repeats at different scales:
  1. Scale nesting: split Llama's data into halves/quarters/eighths, check S and E stability
  2. Task-subset nesting: split by task difficulty, check per-bin regime placement
  3. Parameter stability: metallic (k, beta, t*) across random subsets
  4. Cross-model nesting: within each code model, split by temperature, check S structure

Produces a summary table and diagnostic for Paper 5 mention + Paper 6 flag.

Usage:
    python experiments/paper5/p5_self_similarity.py
"""
import sys, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from regime_steering.frontier import compute_gec0, lock_frontier_from_calibration, soft_clamp_gec0
from regime_steering.paper5_pairing import pair_and_merge_random_disjoint
from regime_steering.metallic_odds import fit_metallic_vs_nulls

# ── Config ────────────────────────────────────────────────────────────
TRANSFORM  = "odds"
CLAMP_EPS  = 1e-9
N_PAIRINGS = 30
BASE_SEED  = 42
N_BOOTSTRAP = 50  # for scale nesting

DATA  = ROOT / "data"
OUT   = ROOT / "artifacts" / "paper5" / "self_similarity"
OUT.mkdir(parents=True, exist_ok=True)


def compute_E_block(df, cmax, n_pairings=N_PAIRINGS, base_seed=BASE_SEED):
    """Compute E stats for a data block."""
    es, ks, betas, tstars = [], [], [], []
    for j in range(n_pairings):
        try:
            t_n, t_np1, pairs = pair_and_merge_random_disjoint(
                df, cmax=cmax, y_col="Y", x_col="X",
                transform=TRANSFORM, clamp=True, clamp_eps=CLAMP_EPS,
                rng_seed=base_seed + j,
            )
            result = fit_metallic_vs_nulls(t_n, t_np1)
            es.append(result.evidence_per_pair)
            ks.append(result.k)
            betas.append(result.beta)
            if result.t_star is not None and np.isfinite(result.t_star):
                tstars.append(result.t_star)
        except Exception:
            continue

    if len(es) == 0:
        return None

    y = df["Y"].values.astype(float)
    x = df["X"].values.astype(float)
    gec0 = compute_gec0(y, x, cmax)
    gec0_c = soft_clamp_gec0(gec0, upper=1.0, eps=CLAMP_EPS)

    return {
        "n_rows": len(df),
        "n_pairs": len(es),
        "S_mean": float(np.mean(gec0_c)),
        "S_sd": float(np.std(gec0_c)),
        "E_mean": float(np.mean(es)),
        "E_sd": float(np.std(es)),
        "E_min": float(np.min(es)),
        "E_max": float(np.max(es)),
        "k_mean": float(np.mean(ks)),
        "k_sd": float(np.std(ks)),
        "beta_mean": float(np.mean(betas)),
        "beta_sd": float(np.std(betas)),
        "t_star_mean": float(np.mean(tstars)) if tstars else None,
        "t_star_sd": float(np.std(tstars)) if len(tstars) > 1 else None,
    }


# ═══════════════════════════════════════════════════════════════════════
# TEST 1: Scale Nesting — split into halves/quarters/eighths
# ═══════════════════════════════════════════════════════════════════════

def test_scale_nesting(df, cmax, model_label):
    """Split data into progressively smaller random subsets and compute E at each scale."""
    print(f"\n{'='*70}")
    print(f"TEST 1: Scale Nesting — {model_label}")
    print(f"{'='*70}")

    rng = np.random.default_rng(42)
    rows = []

    # Full dataset
    result = compute_E_block(df, cmax)
    result["scale"] = "full"
    result["scale_n"] = 1
    result["subset_id"] = 0
    result["model"] = model_label
    rows.append(result)
    print(f"  full    (n={result['n_rows']:>4}): S={result['S_mean']:.4f}  E={result['E_mean']:+.4f}  "
          f"k={result['k_mean']:.3f}  t*={result.get('t_star_mean', 'N/A')}")

    # Halves, quarters, eighths
    for scale_name, n_splits in [("half", 2), ("quarter", 4), ("eighth", 8)]:
        indices = rng.permutation(len(df))
        split_size = len(indices) // n_splits

        for i in range(n_splits):
            subset_idx = indices[i * split_size : (i + 1) * split_size]
            sub_df = df.iloc[subset_idx].reset_index(drop=True)

            if len(sub_df) < 50:  # minimum for meaningful E
                continue

            res = compute_E_block(sub_df, cmax)
            if res is None:
                continue
            res["scale"] = scale_name
            res["scale_n"] = n_splits
            res["subset_id"] = i
            res["model"] = model_label
            rows.append(res)

        # Summary for this scale
        scale_rows = [r for r in rows if r["scale"] == scale_name]
        if scale_rows:
            e_vals = [r["E_mean"] for r in scale_rows]
            s_vals = [r["S_mean"] for r in scale_rows]
            print(f"  {scale_name:<8} ({n_splits} x {split_size}): "
                  f"S={np.mean(s_vals):.4f} +/- {np.std(s_vals):.4f}  "
                  f"E={np.mean(e_vals):+.4f} +/- {np.std(e_vals):.4f}  "
                  f"E_range=[{min(e_vals):+.3f}, {max(e_vals):+.3f}]")

    return rows


# ═══════════════════════════════════════════════════════════════════════
# TEST 2: Task-Subset Nesting — split by task difficulty
# ═══════════════════════════════════════════════════════════════════════

def test_task_difficulty_nesting(df, cmax, model_label):
    """Split tasks into difficulty bins and check per-bin regime placement."""
    print(f"\n{'='*70}")
    print(f"TEST 2: Task-Difficulty Nesting — {model_label}")
    print(f"{'='*70}")

    # Compute mean Y per task as difficulty proxy (higher Y = easier)
    task_means = df.groupby("task_id")["Y"].mean().reset_index()
    task_means.columns = ["task_id", "mean_Y"]

    # Tercile split
    terciles = np.percentile(task_means["mean_Y"], [33, 67])
    task_means["difficulty"] = pd.cut(
        task_means["mean_Y"],
        bins=[-np.inf, terciles[0], terciles[1], np.inf],
        labels=["hard", "medium", "easy"]
    )

    rows = []
    for diff_label in ["hard", "medium", "easy"]:
        task_ids = task_means[task_means["difficulty"] == diff_label]["task_id"].values
        sub_df = df[df["task_id"].isin(task_ids)].reset_index(drop=True)

        if len(sub_df) < 50:
            continue

        res = compute_E_block(sub_df, cmax)
        if res is None:
            continue
        res["difficulty"] = diff_label
        res["model"] = model_label
        res["n_tasks"] = len(task_ids)
        rows.append(res)

        regime = ("saturated" if res["S_mean"] >= 0.90
                  else "intermediate" if res["S_mean"] >= 0.50
                  else "slack")
        print(f"  {diff_label:<8} ({len(task_ids)} tasks, n={res['n_rows']}): "
              f"S={res['S_mean']:.4f} ({regime})  E={res['E_mean']:+.4f}  "
              f"k={res['k_mean']:.3f}")

    return rows


# ═══════════════════════════════════════════════════════════════════════
# TEST 3: Parameter Stability (bootstrap)
# ═══════════════════════════════════════════════════════════════════════

def test_parameter_stability(df, cmax, model_label):
    """Bootstrap resample and check metallic parameter stability."""
    print(f"\n{'='*70}")
    print(f"TEST 3: Parameter Stability (Bootstrap) — {model_label}")
    print(f"{'='*70}")

    rng = np.random.default_rng(123)
    all_k, all_beta, all_tstar, all_E = [], [], [], []

    for b in range(N_BOOTSTRAP):
        boot_idx = rng.choice(len(df), size=len(df), replace=True)
        boot_df = df.iloc[boot_idx].reset_index(drop=True)

        try:
            t_n, t_np1, _ = pair_and_merge_random_disjoint(
                boot_df, cmax=cmax, y_col="Y", x_col="X",
                transform=TRANSFORM, clamp=True, clamp_eps=CLAMP_EPS,
                rng_seed=BASE_SEED + b,
            )
            result = fit_metallic_vs_nulls(t_n, t_np1)
            all_k.append(result.k)
            all_beta.append(result.beta)
            all_E.append(result.evidence_per_pair)
            if result.t_star is not None and np.isfinite(result.t_star):
                all_tstar.append(result.t_star)
        except Exception:
            continue

    print(f"  Bootstrap samples: {len(all_E)} / {N_BOOTSTRAP}")
    if all_E:
        print(f"  E:     {np.mean(all_E):+.4f} +/- {np.std(all_E):.4f}  "
              f"[{np.percentile(all_E, 5):+.3f}, {np.percentile(all_E, 95):+.3f}] (90% CI)")
        print(f"  k:     {np.mean(all_k):.4f} +/- {np.std(all_k):.4f}")
        print(f"  beta:  {np.mean(all_beta):.4f} +/- {np.std(all_beta):.4f}")
        if all_tstar:
            print(f"  t*:    {np.mean(all_tstar):.4f} +/- {np.std(all_tstar):.4f}  "
                  f"[{np.percentile(all_tstar, 5):.3f}, {np.percentile(all_tstar, 95):.3f}] (90% CI)")
            # Compare to golden ratio
            phi = (1 + np.sqrt(5)) / 2
            print(f"  phi:   {phi:.4f}  |  t*/phi = {np.mean(all_tstar)/phi:.3f}")

    return {
        "model": model_label,
        "E_mean": float(np.mean(all_E)) if all_E else None,
        "E_sd": float(np.std(all_E)) if all_E else None,
        "k_mean": float(np.mean(all_k)) if all_k else None,
        "k_sd": float(np.std(all_k)) if all_k else None,
        "beta_mean": float(np.mean(all_beta)) if all_beta else None,
        "beta_sd": float(np.std(all_beta)) if all_beta else None,
        "t_star_mean": float(np.mean(all_tstar)) if all_tstar else None,
        "t_star_sd": float(np.std(all_tstar)) if all_tstar else None,
    }


# ═══════════════════════════════════════════════════════════════════════
# TEST 4: Cross-Model Regime Nesting
# ═══════════════════════════════════════════════════════════════════════

def test_cross_model_nesting(df_all, cmax):
    """For each code model, check if within-temperature slices show the same regime."""
    print(f"\n{'='*70}")
    print(f"TEST 4: Cross-Model Regime Nesting (within-temp slices)")
    print(f"{'='*70}")

    rows = []
    for model_id, model_df in df_all.groupby("model_id"):
        if model_df["intervention_id"].iloc[0] != "baseline":
            continue

        short = model_id.split("::")[-1]
        temp_results = []

        for temp, temp_df in model_df.groupby("temperature"):
            temp_df = temp_df.reset_index(drop=True)
            if len(temp_df) < 50:
                continue

            res = compute_E_block(temp_df, cmax, n_pairings=15)
            if res is None:
                continue
            res["model"] = short
            res["temperature"] = float(temp)
            temp_results.append(res)
            rows.append(res)

        if temp_results:
            s_vals = [r["S_mean"] for r in temp_results]
            e_vals = [r["E_mean"] for r in temp_results]
            print(f"  {short:<25} S=[{min(s_vals):.4f}-{max(s_vals):.4f}]  "
                  f"E=[{min(e_vals):+.4f} to {max(e_vals):+.4f}]  "
                  f"S_range={max(s_vals)-min(s_vals):.4f}")

    return rows


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    # Load code data
    df = pd.read_csv(DATA / "p5_wave2_code_with_intervention.csv")
    calib = pd.read_csv(DATA / "p5_wave2_code_calib.csv")
    frontier_dict = lock_frontier_from_calibration(calib)
    cmax = frontier_dict["__global__"].cmax
    print(f"Code C_max = {cmax}")

    # Focus on baselines
    df_base = df[df["intervention_id"] == "baseline"].copy()

    # Llama is the anchor model
    llama = df_base[df_base["model_id"] == "groq::llama-3.3-70b-versatile"].reset_index(drop=True)
    print(f"Llama baseline rows: {len(llama)}")

    # Run all 4 tests
    scale_rows = test_scale_nesting(llama, cmax, "Llama-3.3-70b")
    task_rows = test_task_difficulty_nesting(llama, cmax, "Llama-3.3-70b")
    param_stability = test_parameter_stability(llama, cmax, "Llama-3.3-70b")
    nesting_rows = test_cross_model_nesting(df_base, cmax)

    # Also run scale nesting for one non-Llama model (GPT-4.1) as contrast
    gpt = df_base[df_base["model_id"] == "openai::gpt-4.1"].reset_index(drop=True)
    scale_rows_gpt = test_scale_nesting(gpt, cmax, "GPT-4.1")

    # Also run task difficulty nesting for GPT-4.1
    task_rows_gpt = test_task_difficulty_nesting(gpt, cmax, "GPT-4.1")

    # ── Save results ──────────────────────────────────────────────────
    pd.DataFrame(scale_rows + scale_rows_gpt).to_csv(OUT / "scale_nesting.csv", index=False)
    pd.DataFrame(task_rows + task_rows_gpt).to_csv(OUT / "task_difficulty_nesting.csv", index=False)
    pd.DataFrame([param_stability]).to_csv(OUT / "parameter_stability.csv", index=False)
    pd.DataFrame(nesting_rows).to_csv(OUT / "cross_model_nesting.csv", index=False)

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("SELF-SIMILARITY SUMMARY")
    print(f"{'='*70}")

    # Key question: does Llama's positive E survive at smaller scales?
    llama_scales = [r for r in scale_rows if r["model"] == "Llama-3.3-70b"]
    for r in llama_scales:
        regime = ("saturated" if r["S_mean"] >= 0.90
                  else "intermediate" if r["S_mean"] >= 0.50
                  else "slack")
        e_sign = "+" if r["E_mean"] > 0 else "-"
        print(f"  Llama {r['scale']:<8} subset={r['subset_id']}: "
              f"n={r['n_rows']:>4}  S={r['S_mean']:.4f} ({regime})  "
              f"E={r['E_mean']:+.4f} ({e_sign})")

    # Self-similarity verdict
    full_E = next(r["E_mean"] for r in llama_scales if r["scale"] == "full")
    half_Es = [r["E_mean"] for r in llama_scales if r["scale"] == "half"]
    quarter_Es = [r["E_mean"] for r in llama_scales if r["scale"] == "quarter"]
    eighth_Es = [r["E_mean"] for r in llama_scales if r["scale"] == "eighth"]

    print(f"\n  Full E:     {full_E:+.4f}")
    if half_Es:
        print(f"  Half E:     {np.mean(half_Es):+.4f} +/- {np.std(half_Es):.4f}  "
              f"({sum(1 for e in half_Es if e > 0)}/{len(half_Es)} positive)")
    if quarter_Es:
        print(f"  Quarter E:  {np.mean(quarter_Es):+.4f} +/- {np.std(quarter_Es):.4f}  "
              f"({sum(1 for e in quarter_Es if e > 0)}/{len(quarter_Es)} positive)")
    if eighth_Es:
        print(f"  Eighth E:   {np.mean(eighth_Es):+.4f} +/- {np.std(eighth_Es):.4f}  "
              f"({sum(1 for e in eighth_Es if e > 0)}/{len(eighth_Es)} positive)")

    print(f"\n  Results saved to: {OUT}")


if __name__ == "__main__":
    main()
