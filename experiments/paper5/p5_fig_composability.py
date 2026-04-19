#!/usr/bin/env python
"""
Paper 5 Figure: Regime Composability Under Nesting.

Shows that CSK regime framework produces consistent results across
nested ecologies (full → half → quarter → eighth).

Panel A: S stability across scales (Llama + GPT-4.1 contrast)
Panel B: E attenuation across scales (Llama positive, GPT-4.1 negative)
Panel C: Bootstrap parameter stability (k, t*) for Llama

For IEEE SMC paper — composability discussion section.
"""
import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = pathlib.Path(__file__).resolve().parents[2]
ART  = ROOT / "artifacts" / "paper5" / "self_similarity"
OUT  = ROOT / "artifacts" / "paper5" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────
df_scale = pd.read_csv(ART / "scale_nesting.csv")
df_param = pd.read_csv(ART / "parameter_stability.csv")

SCALES = ["full", "half", "quarter", "eighth"]
SCALE_N = {"full": 1000, "half": 500, "quarter": 250, "eighth": 125}

# ── Figure ─────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# ═══════════════════════════════════════════════════════════════════════
# PANEL A: S Stability + E Attenuation (combined)
# ═══════════════════════════════════════════════════════════════════════

for model_label, color, marker in [("Llama-3.3-70b", "#D62728", "o"),
                                     ("GPT-4.1", "#1F77B4", "s")]:
    sub = df_scale[df_scale["model"] == model_label]

    s_means = []
    s_sds = []
    e_means = []
    e_sds = []
    frac_pos = []
    x_positions = []

    for i, scale in enumerate(SCALES):
        scale_data = sub[sub["scale"] == scale]
        if scale_data.empty:
            continue
        s_vals = scale_data["S_mean"].values
        e_vals = scale_data["E_mean"].values

        s_means.append(np.mean(s_vals))
        s_sds.append(np.std(s_vals) if len(s_vals) > 1 else 0)
        e_means.append(np.mean(e_vals))
        e_sds.append(np.std(e_vals) if len(e_vals) > 1 else 0)
        frac_pos.append(sum(1 for e in e_vals if e > 0) / len(e_vals))
        x_positions.append(i)

    # Panel A: S
    ax1.errorbar(x_positions, s_means, yerr=s_sds, color=color,
                 marker=marker, markersize=8, linewidth=2, capsize=4,
                 label=f"{model_label}", zorder=3)

# Regime band shading
ax1.axhspan(0.50, 0.90, alpha=0.08, color="#2CA02C", zorder=0)
ax1.axhline(y=0.90, color="#CCCCCC", linestyle="--", linewidth=0.8)
ax1.axhline(y=0.50, color="#CCCCCC", linestyle="--", linewidth=0.8)
ax1.text(3.3, 0.91, "saturated", fontsize=8, color="#999999", style="italic")
ax1.text(3.3, 0.48, "slack", fontsize=8, color="#999999", style="italic")

ax1.set_xticks(range(len(SCALES)))
ax1.set_xticklabels([f"{s}\n(n={SCALE_N[s]})" for s in SCALES], fontsize=9)
ax1.set_ylabel("Saturation  $S$", fontsize=11)
ax1.set_title("(A)  Regime Placement Under Nesting", fontsize=11, fontweight="bold")
ax1.legend(fontsize=10, loc="center left")
ax1.set_ylim(0.75, 0.92)
ax1.grid(axis="y", alpha=0.15)

# ═══════════════════════════════════════════════════════════════════════
# PANEL B: E Attenuation + Positive Fraction
# ═══════════════════════════════════════════════════════════════════════

width = 0.35
for j, (model_label, color) in enumerate([("Llama-3.3-70b", "#D62728"),
                                            ("GPT-4.1", "#1F77B4")]):
    sub = df_scale[df_scale["model"] == model_label]
    offset = -width/2 + j * width

    for i, scale in enumerate(SCALES):
        scale_data = sub[sub["scale"] == scale]
        if scale_data.empty:
            continue
        e_vals = scale_data["E_mean"].values

        # Individual dots for each subset
        for e_val in e_vals:
            alpha = 0.6 if len(e_vals) > 1 else 0.9
            ax2.scatter(i + offset, e_val, color=color, alpha=alpha,
                       s=40, zorder=3, edgecolors="white", linewidth=0.5)

        # Mean bar
        mean_e = np.mean(e_vals)
        ax2.plot([i + offset - 0.08, i + offset + 0.08], [mean_e, mean_e],
                color=color, linewidth=3, zorder=4)

        # Annotate positive fraction for Llama at each scale
        if model_label == "Llama-3.3-70b" and len(e_vals) > 1:
            n_pos = sum(1 for e in e_vals if e > 0)
            y_annot = min(max(e_vals) + 0.08, 0.88)  # clamp inside axes
            ax2.text(i + offset, y_annot, f"{n_pos}/{len(e_vals)}",
                     fontsize=7.5, ha="center", color=color, fontweight="bold",
                     clip_on=True)

ax2.axhline(y=0, color="black", linewidth=0.8, zorder=2)
ax2.set_xticks(range(len(SCALES)))
ax2.set_xticklabels([f"{s}\n(n={SCALE_N[s]})" for s in SCALES], fontsize=9)
ax2.set_ylabel("Structural Evidence  $E$  (per pair)", fontsize=11)
ax2.set_title("(B)  Evidence Attenuation Under Nesting", fontsize=11, fontweight="bold")
ax2.set_ylim(-0.85, 0.95)
ax2.grid(axis="y", alpha=0.15)

# Legend
legend_elements = [
    Patch(facecolor="#D62728", alpha=0.7, label="Llama-3.3-70b (positive E)"),
    Patch(facecolor="#1F77B4", alpha=0.7, label="GPT-4.1 (negative E)"),
]
ax2.legend(handles=legend_elements, fontsize=9, loc="upper right")

fig.subplots_adjust(bottom=0.15, top=0.92, left=0.07, right=0.97, wspace=0.28)

# ── Save ──────────────────────────────────────────────────────────────
out_png = OUT / "fig_composability.png"
out_pdf = OUT / "fig_composability.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
plt.close()

# ── Print the frozen table ────────────────────────────────────────────
print("\n" + "="*90)
print("COMPOSABILITY TABLE — Code Domain, Local Frontier")
print("="*90)
print(f"{'Model':<16} {'Scale':<10} {'n':>5} {'S_mean':>7} {'S_sd':>6} "
      f"{'E_mean':>8} {'E_sd':>6} {'Frac+':>6} {'k_mean':>8}")
print("-"*90)

for model_label in ["Llama-3.3-70b", "GPT-4.1"]:
    sub = df_scale[df_scale["model"] == model_label]
    for scale in SCALES:
        scale_data = sub[sub["scale"] == scale]
        if scale_data.empty:
            continue
        s_vals = scale_data["S_mean"].values
        e_vals = scale_data["E_mean"].values
        k_vals = scale_data["k_mean"].values
        n_per = int(scale_data["n_rows"].iloc[0])
        n_subsets = len(e_vals)
        frac = sum(1 for e in e_vals if e > 0) / len(e_vals)

        print(f"{model_label:<16} {scale:<10} {n_per:>5} "
              f"{np.mean(s_vals):>7.4f} {np.std(s_vals):>6.4f} "
              f"{np.mean(e_vals):>+8.4f} {np.std(e_vals):>6.4f} "
              f"{frac:>6.0%} {np.mean(k_vals):>8.3f}")
    print()

# Bootstrap stability summary
print("BOOTSTRAP PARAMETER STABILITY (Llama-3.3-70b, 50 resamples):")
for col in ["E_mean", "E_sd", "k_mean", "k_sd", "t_star_mean", "t_star_sd"]:
    val = df_param[col].iloc[0]
    if pd.notna(val):
        print(f"  {col:<15} = {val:.4f}")
