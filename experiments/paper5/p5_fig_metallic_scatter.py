#!/usr/bin/env python
"""
Paper 5 Figure: Metallic Scatter Plots.

Pedagogical figure showing what metallic structure looks like in (t_n, t_{n+1})
space. Two panels contrasting positive vs negative evidence:

Panel A: Llama-3.3-70b on Code (E=+0.71, positive — metallic fit wins)
Panel B: Cohere Command-R on Code (E=-0.65, negative — slope null wins)

Uses locked config: odds transform, random disjoint pairing, domain-local C_max.

For IEEE SMC paper.
"""
import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from regime_steering.frontier import compute_gec0, lock_frontier_from_calibration, soft_clamp_gec0
from regime_steering.paper5_pairing import pair_and_merge_random_disjoint
from regime_steering.metallic_odds import fit_metallic_vs_nulls
from regime_steering.slices import transform_gec0_to_t

OUT = ROOT / "artifacts" / "paper5" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TRANSFORM  = "odds"
CLAMP_EPS  = 1e-9
SEED       = 42


def make_panel(ax, df, cmax, title, color, panel_label):
    """Generate one metallic scatter panel."""
    y = df["Y"].values.astype(float)
    x = df["X"].values.astype(float)

    # Generate (t_n, t_{n+1}) via random disjoint pairing
    t_n, t_np1, _ = pair_and_merge_random_disjoint(
        df, cmax=cmax, y_col="Y", x_col="X",
        transform=TRANSFORM, clamp=True, clamp_eps=CLAMP_EPS,
        rng_seed=SEED,
    )

    # Fit metallic model
    fit = fit_metallic_vs_nulls(t_n, t_np1, transform=TRANSFORM)

    # Filter extreme outliers for cleaner plot (3rd–97th percentile)
    p_lo, p_hi = np.percentile(t_n, [3, 97])
    mask = (t_n >= p_lo) & (t_n <= p_hi)
    t_n_f = t_n[mask]
    t_np1_f = t_np1[mask]

    # Scatter points
    ax.scatter(t_n_f, t_np1_f, color=color, s=12, alpha=0.35, edgecolors="none", zorder=3)

    # Metallic fit curve: t_{n+1} = k + beta / t_n
    t_range = np.linspace(max(t_n_f.min(), 0.01), t_n_f.max(), 200)
    t_pred = fit.k + fit.beta / t_range
    ax.plot(t_range, t_pred, color="#D62728", linewidth=2.5, label="metallic fit", zorder=5)

    # Null model overlay
    if fit.best_null == "const":
        null_val = np.mean(t_np1)
        ax.axhline(y=null_val, color="#999999", linewidth=1.5, linestyle="--",
                    label="const null", zorder=4)
    else:
        # slope null: t_{n+1} = alpha * t_n (through origin)
        X_s = t_n.reshape(-1, 1)
        alpha = float(np.linalg.lstsq(X_s, t_np1, rcond=None)[0][0])
        slope_line = alpha * t_range
        ax.plot(t_range, slope_line, color="#999999", linewidth=1.5, linestyle="--",
                label="slope null", zorder=4)

    # Fixed point t* (if positive E)
    if fit.t_star is not None and np.isfinite(fit.t_star) and fit.evidence_per_pair > 0:
        ax.axvline(x=fit.t_star, color="#2CA02C", linewidth=1.0, linestyle=":",
                   alpha=0.6, label=f"$t^* = {fit.t_star:.1f}$", zorder=4)
        ax.axhline(y=fit.t_star, color="#2CA02C", linewidth=1.0, linestyle=":",
                   alpha=0.6, zorder=4)

    # Identity line for reference
    diag_range = np.linspace(t_range[0], t_range[-1], 50)
    ax.plot(diag_range, diag_range, ":", color="#CCCCCC", linewidth=0.8, alpha=0.5, zorder=1)

    # Panel title (short) and in-plot stats box
    ax.set_title(f"{panel_label}  {title}", fontsize=11, fontweight="bold")

    e_sign = "+" if fit.evidence_per_pair > 0 else ""
    stats_text = (f"$E = {e_sign}{fit.evidence_per_pair:.2f}$\n"
                  f"$k = {fit.k:.1f}$,  $\\beta = {fit.beta:.1f}$\n"
                  f"best null = {fit.best_null}")
    ax.text(0.97, 0.03, stats_text, transform=ax.transAxes,
            fontsize=8, verticalalignment="bottom", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#CCCCCC", alpha=0.85))
    ax.set_xlabel("$t_n$  (mean odds of pair elements)", fontsize=10)
    ax.set_ylabel("$t_{n+1}$  (odds of merged pair)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.12)

    return fit


# ── Load code data ────────────────────────────────────────────────────
df_code = pd.read_csv(ROOT / "data" / "p5_wave2_code_with_intervention.csv")
code_calib = pd.read_csv(ROOT / "data" / "p5_wave2_code_calib.csv")
code_frontier = lock_frontier_from_calibration(code_calib)
code_cmax = code_frontier["__global__"].cmax
print(f"Code C_max = {code_cmax}")

# ── Extract model slices ──────────────────────────────────────────────
# Panel A: Llama (positive E anchor)
llama = df_code[(df_code["model_id"] == "groq::llama-3.3-70b-versatile") &
                (df_code["intervention_id"] == "baseline")].reset_index(drop=True)
print(f"Llama baseline: {len(llama)} rows")

# Panel B: Cohere Command-R (negative E contrast)
cohere = df_code[(df_code["model_id"] == "cohere::command-r-08-2024") &
                 (df_code["intervention_id"] == "baseline")].reset_index(drop=True)
print(f"Cohere baseline: {len(cohere)} rows")

# ── Figure ─────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

print("\nPanel A: Llama (positive E)...")
fit_llama = make_panel(ax1, llama, code_cmax,
                       "Llama-3.3-70b (Code Baseline)",
                       "#D62728", "(A)")

print("Panel B: Cohere (negative E)...")
fit_cohere = make_panel(ax2, cohere, code_cmax,
                        "Command-R (Code Baseline)",
                        "#1F77B4", "(B)")

plt.tight_layout()

# ── Save ──────────────────────────────────────────────────────────────
out_png = OUT / "fig_metallic_scatter.png"
out_pdf = OUT / "fig_metallic_scatter.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"\nSaved: {out_png}")
print(f"Saved: {out_pdf}")
plt.close()

# Print fit summaries
print(f"\n{'='*70}")
print("FIT SUMMARIES")
print(f"{'='*70}")
for name, fit in [("Llama (positive)", fit_llama), ("Cohere (negative)", fit_cohere)]:
    print(f"\n  {name}:")
    print(f"    E = {fit.evidence_per_pair:+.4f} per pair ({fit.n_pairs} pairs)")
    print(f"    k = {fit.k:.4f}, beta = {fit.beta:.4f}")
    print(f"    t* = {fit.t_star:.4f}" if fit.t_star and np.isfinite(fit.t_star) else "    t* = n/a")
    print(f"    RMSE: metallic={fit.rmse_metallic:.4f}, null={fit.rmse_best_null:.4f}")
    print(f"    Best null: {fit.best_null}")
    print(f"    AIC: metallic={fit.aic_metallic:.1f}, const={fit.aic_null_const:.1f}, slope={fit.aic_null_slope:.1f}")
