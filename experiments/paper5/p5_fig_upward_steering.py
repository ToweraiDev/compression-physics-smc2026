#!/usr/bin/env python
"""
Paper 5 Figure: Upward Steering Failure in Summarization.

Shows that all 5 interventions push S downward (deeper into slack),
confirming that surface-level interventions are inherently cost-expansive
and cannot close the gap to the domain-local frontier.

Panel A: S shift per intervention per model (grouped bar, baseline reference line)
Panel B: Cost expansion (X) vs quality gain (Y) — why everything goes down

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
from matplotlib.patches import Patch

ROOT = pathlib.Path(__file__).resolve().parents[2]
ART  = ROOT / "artifacts" / "paper5" / "upward_steering"
OUT  = ROOT / "artifacts" / "paper5" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ART / "upward_steering_results.csv")

MODELS = {
    "openai::gpt-4.1":               {"short": "GPT-4.1",     "color": "#1F77B4"},
    "cohere::command-r-08-2024":      {"short": "Command-R",   "color": "#FF7F0E"},
    "mistral::mistral-small-latest":  {"short": "Mistral",     "color": "#2CA02C"},
}

INTERVENTIONS = ["fewshot_1", "fewshot_3", "system_scaffolded", "max_tokens_64", "max_tokens_128"]
INTERV_LABELS = ["1-shot", "3-shot", "Scaffolded", "max_tok=64", "max_tok=128"]

# ── Figure ─────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})

# ═══════════════════════════════════════════════════════════════════════
# PANEL A: Delta-S per intervention per model
# ═══════════════════════════════════════════════════════════════════════

n_interv = len(INTERVENTIONS)
n_models = len(MODELS)
width = 0.22
x = np.arange(n_interv)

for j, (model_id, cfg) in enumerate(MODELS.items()):
    base = df[(df["model_id"] == model_id) & (df["intervention_id"] == "baseline")]
    if base.empty:
        continue
    s_base = base.iloc[0]["S_mean"]

    delta_s = []
    for iid in INTERVENTIONS:
        row = df[(df["model_id"] == model_id) & (df["intervention_id"] == iid)]
        if not row.empty:
            delta_s.append(row.iloc[0]["S_mean"] - s_base)
        else:
            delta_s.append(0)

    offset = (j - 1) * width
    bars = ax1.bar(x + offset, delta_s, width, color=cfg["color"], alpha=0.8,
                   label=f'{cfg["short"]} (base S={s_base:.2f})',
                   edgecolor="white", zorder=3)

ax1.axhline(y=0, color="black", linewidth=1.0, zorder=2)
ax1.set_xticks(x)
ax1.set_xticklabels(INTERV_LABELS, fontsize=9, rotation=20, ha="right")
ax1.set_ylabel("$\\Delta S$  (intervention $-$ baseline)", fontsize=11)
ax1.set_title("(A)  All Interventions Push $S$ Down", fontsize=11, fontweight="bold")
ax1.legend(fontsize=9, loc="lower left")
ax1.grid(axis="y", alpha=0.15)
ax1.set_ylim(-0.42, 0.05)

# Annotate "deeper into slack" arrow
ax1.annotate("", xy=(4.5, -0.38), xytext=(4.5, -0.05),
             arrowprops=dict(arrowstyle="->", color="#666666", lw=2))
ax1.text(4.7, -0.22, "deeper\ninto\nslack", fontsize=8, color="#666666",
         ha="left", va="center", style="italic")

# ═══════════════════════════════════════════════════════════════════════
# PANEL B: Cost expansion (X ratio) vs Quality gain (Y ratio)
# ═══════════════════════════════════════════════════════════════════════

for model_id, cfg in MODELS.items():
    base = df[(df["model_id"] == model_id) & (df["intervention_id"] == "baseline")]
    if base.empty:
        continue
    x_base = base.iloc[0]["mean_X"]
    y_base = base.iloc[0]["mean_Y"]

    for iid, label in zip(INTERVENTIONS, INTERV_LABELS):
        row = df[(df["model_id"] == model_id) & (df["intervention_id"] == iid)]
        if row.empty:
            continue
        x_ratio = row.iloc[0]["mean_X"] / x_base
        y_ratio = row.iloc[0]["mean_Y"] / y_base

        marker = "o"
        size = 60
        ax2.scatter(x_ratio, y_ratio, color=cfg["color"], s=size,
                   alpha=0.8, edgecolors="white", linewidth=0.5, zorder=3)

        # Label few-shot points (the extreme ones)
        if "fewshot" in iid:
            ax2.annotate(label, xy=(x_ratio, y_ratio),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=7, color=cfg["color"], alpha=0.7)

# Diagonal: Y/X preserved (efficiency-neutral line)
diag = np.linspace(0.5, 7.0, 50)
ax2.plot(diag, diag, "--", color="#CCCCCC", linewidth=1.5, zorder=1, label="$Y/X$ preserved")

# Region labels
ax2.fill_between(diag, diag, 7, alpha=0.04, color="green", zorder=0)
ax2.fill_between(diag, 0, diag, alpha=0.04, color="red", zorder=0)
ax2.text(1.5, 1.38, "$S$ would rise\n(Y grows faster)", fontsize=8,
         color="#2CA02C", alpha=0.6, style="italic")
ax2.text(3.5, 0.85, "$S$ falls\n(X grows faster)", fontsize=8,
         color="#D62728", alpha=0.6, style="italic")

ax2.set_xlabel("Cost expansion  $\\bar{X}_{interv} / \\bar{X}_{base}$", fontsize=11)
ax2.set_ylabel("Quality gain  $\\bar{Y}_{interv} / \\bar{Y}_{base}$", fontsize=11)
ax2.set_title("(B)  Cost Grows Faster Than Quality", fontsize=11, fontweight="bold")
ax2.set_xlim(0.5, 7.0)
ax2.set_ylim(0.7, 1.7)
ax2.legend(fontsize=9, loc="upper left")
ax2.grid(alpha=0.15)

# Model legend for Panel B
for model_id, cfg in MODELS.items():
    ax2.scatter([], [], color=cfg["color"], s=60, label=cfg["short"])
ax2.legend(fontsize=8, loc="upper left")

plt.tight_layout()

# ── Save ──────────────────────────────────────────────────────────────
out_png = OUT / "fig_upward_steering.png"
out_pdf = OUT / "fig_upward_steering.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
plt.close()
