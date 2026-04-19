#!/usr/bin/env python
"""
Paper 5 Figure: Code-domain steering under local frontier.

Panel A (left):  S vs temperature for code models, baseline vs system_concise
Panel B (right): Model-level E bar chart, baseline vs system_concise

Generates publication-quality figure for IEEE SMC.
"""
import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = pathlib.Path(__file__).resolve().parents[2]
ART  = ROOT / "artifacts" / "paper5" / "model_level_E"
OUT  = ROOT / "artifacts" / "paper5" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────
df_temp = pd.read_csv(ART / "S_by_temperature.csv")
df_E    = pd.read_csv(ART / "model_level_E_results.csv")

# Filter to code domain only
df_temp = df_temp[df_temp["domain"] == "code"].copy()
df_E    = df_E[df_E["domain"] == "code"].copy()

# ── Model display config ──────────────────────────────────────────────
# 4 intervention-tested models + 2 baseline-only
MODEL_CFG = {
    "groq::llama-3.3-70b-versatile":       {"short": "Llama-3.3-70b",  "color": "#D62728", "marker": "o", "has_interv": True},
    "mistral::mistral-small-latest":        {"short": "Mistral-small",  "color": "#2CA02C", "marker": "s", "has_interv": True},
    "openai::gpt-4.1":                      {"short": "GPT-4.1",       "color": "#1F77B4", "marker": "^", "has_interv": True},
    "cohere::command-r-08-2024":            {"short": "Command-R",     "color": "#FF7F0E", "marker": "D", "has_interv": True},
    "anthropic::claude-3-haiku-20240307":   {"short": "Haiku",         "color": "#9467BD", "marker": "v", "has_interv": False},
    "anthropic::claude-sonnet-4-5-20250929":{"short": "Sonnet-4.5",    "color": "#8C564B", "marker": "P", "has_interv": False},
}

# ── Figure setup ──────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})

# ═══════════════════════════════════════════════════════════════════════
# PANEL A: S vs Temperature
# ═══════════════════════════════════════════════════════════════════════

# Regime boundary lines
ax1.axhline(y=0.90, color="#CCCCCC", linestyle="--", linewidth=1.0, zorder=0)
ax1.axhline(y=0.50, color="#CCCCCC", linestyle="--", linewidth=1.0, zorder=0)

# Shade intermediate band
ax1.axhspan(0.50, 0.90, alpha=0.06, color="#2CA02C", zorder=0)

# Label regime zones
ax1.text(0.15, 0.92, "saturated", fontsize=8, color="#999999", style="italic",
         transform=ax1.get_xaxis_transform())
ax1.text(0.15, 0.48, "slack", fontsize=8, color="#999999", style="italic",
         transform=ax1.get_xaxis_transform())

for model_id, cfg in MODEL_CFG.items():
    sub_base = df_temp[(df_temp["model_id"] == model_id) & (df_temp["intervention_id"] == "baseline")]
    if sub_base.empty:
        continue
    sub_base = sub_base.sort_values("temperature")

    # Baseline line (solid)
    ax1.plot(sub_base["temperature"], sub_base["S_mean"],
             color=cfg["color"], marker=cfg["marker"], markersize=6,
             linewidth=2.0, linestyle="-", label=f'{cfg["short"]} baseline',
             zorder=3)

    # system_concise line (dashed) if exists
    if cfg["has_interv"]:
        sub_interv = df_temp[(df_temp["model_id"] == model_id) & (df_temp["intervention_id"] == "system_concise")]
        if not sub_interv.empty:
            sub_interv = sub_interv.sort_values("temperature")
            ax1.plot(sub_interv["temperature"], sub_interv["S_mean"],
                     color=cfg["color"], marker=cfg["marker"], markersize=5,
                     linewidth=1.5, linestyle="--",
                     label=f'{cfg["short"]} concise',
                     zorder=3, alpha=0.8)

            # Draw arrow from baseline to intervention at temp=0.8
            base_08 = sub_base[sub_base["temperature"] == 0.8]["S_mean"].values
            interv_08 = sub_interv[sub_interv["temperature"] == 0.8]["S_mean"].values
            if len(base_08) > 0 and len(interv_08) > 0:
                ax1.annotate("", xy=(0.82, interv_08[0]), xytext=(0.82, base_08[0]),
                             arrowprops=dict(arrowstyle="->", color=cfg["color"],
                                             lw=1.2, alpha=0.5))

ax1.set_xlabel("Temperature", fontsize=11)
ax1.set_ylabel("Saturation  $S$  (mean GEC$_0$)", fontsize=11)
ax1.set_title("(A)  Code-Local Steering: $S$ vs Temperature", fontsize=12, fontweight="bold")
ax1.set_xlim(0.1, 1.1)
ax1.set_ylim(0.68, 0.92)
ax1.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax1.legend(fontsize=7.5, loc="lower left", ncol=2, framealpha=0.9)
ax1.grid(axis="y", alpha=0.15)

# ═══════════════════════════════════════════════════════════════════════
# PANEL B: Model-Level E Bar Chart
# ═══════════════════════════════════════════════════════════════════════

# Only show the 4 intervention-tested models + Llama highlight
interv_models = [m for m, c in MODEL_CFG.items() if c["has_interv"]]
# Add baseline-only for context
all_models = list(MODEL_CFG.keys())

# Prepare bar data
bar_data = []
for model_id in all_models:
    cfg = MODEL_CFG[model_id]
    base = df_E[(df_E["model_id"] == model_id) & (df_E["intervention_id"] == "baseline")]
    interv = df_E[(df_E["model_id"] == model_id) & (df_E["intervention_id"] == "system_concise")]

    if not base.empty:
        bar_data.append({
            "model": cfg["short"],
            "color": cfg["color"],
            "E_base": base.iloc[0]["E_mean"],
            "E_base_sd": base.iloc[0]["E_sd"],
            "E_interv": interv.iloc[0]["E_mean"] if not interv.empty else None,
            "E_interv_sd": interv.iloc[0]["E_sd"] if not interv.empty else None,
            "has_interv": cfg["has_interv"],
        })

n = len(bar_data)
x = np.arange(n)
width = 0.35

# Baseline bars
base_vals = [d["E_base"] for d in bar_data]
base_sds  = [d["E_base_sd"] for d in bar_data]
base_colors = [d["color"] for d in bar_data]

bars_base = ax2.bar(x - width/2, base_vals, width,
                     yerr=base_sds, capsize=3,
                     color=base_colors, alpha=0.7, edgecolor="white",
                     label="baseline", zorder=3)

# Intervention bars (only for models that have them)
for i, d in enumerate(bar_data):
    if d["E_interv"] is not None:
        ax2.bar(i + width/2, d["E_interv"], width,
                yerr=d["E_interv_sd"], capsize=3,
                color=d["color"], alpha=0.4, edgecolor=d["color"],
                linewidth=1.5, hatch="//",
                zorder=3)

# Zero line
ax2.axhline(y=0, color="black", linewidth=0.8, zorder=2)

# Labels
ax2.set_xticks(x)
ax2.set_xticklabels([d["model"] for d in bar_data], fontsize=8, rotation=30, ha="right")
ax2.set_ylabel("Structural Evidence  $E$  (per pair)", fontsize=11)
ax2.set_title("(B)  Model-Level $E$: Code-Local", fontsize=12, fontweight="bold")
ax2.grid(axis="y", alpha=0.15)

# Custom legend for baseline vs concise
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#888888", alpha=0.7, label="baseline"),
    Patch(facecolor="#888888", alpha=0.4, edgecolor="#888888",
          linewidth=1.5, hatch="//", label="system_concise"),
]
ax2.legend(handles=legend_elements, fontsize=9, loc="lower left")

# Annotate Llama
llama_idx = next(i for i, d in enumerate(bar_data) if d["model"] == "Llama-3.3-70b")
ax2.annotate("within-band\namplification",
             xy=(llama_idx + width/2, bar_data[llama_idx]["E_interv"] + 0.35),
             fontsize=7.5, ha="center", color=MODEL_CFG["groq::llama-3.3-70b-versatile"]["color"],
             fontweight="bold")

plt.tight_layout()

# ── Save ──────────────────────────────────────────────────────────────
out_png = OUT / "fig_code_steering.png"
out_pdf = OUT / "fig_code_steering.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
plt.close()

# ── Also generate the core steering table ─────────────────────────────
print("\n" + "="*90)
print("CORE STEERING TABLE — Code Domain, Local Frontier")
print("="*90)
print(f"{'Model':<20} {'S_base':>7} {'S_conc':>7} {'dS':>7} {'E_base':>8} {'E_conc':>8} {'dE':>8} {'null_b':>7} {'null_c':>7}")
print("-"*90)

for model_id in all_models:
    cfg = MODEL_CFG[model_id]
    base_row = df_E[(df_E["model_id"] == model_id) & (df_E["intervention_id"] == "baseline")]
    conc_row = df_E[(df_E["model_id"] == model_id) & (df_E["intervention_id"] == "system_concise")]

    if base_row.empty:
        continue
    b = base_row.iloc[0]
    s_base = b["S_mean"]
    e_base = b["E_mean"]
    null_b = b["best_null_mode"]

    if not conc_row.empty:
        c = conc_row.iloc[0]
        s_conc = c["S_mean"]
        e_conc = c["E_mean"]
        null_c = c["best_null_mode"]
        ds = s_conc - s_base
        de = e_conc - e_base
        print(f"{cfg['short']:<20} {s_base:>7.4f} {s_conc:>7.4f} {ds:>+7.4f} "
              f"{e_base:>+8.4f} {e_conc:>+8.4f} {de:>+8.4f} {null_b:>7} {null_c:>7}")
    else:
        print(f"{cfg['short']:<20} {s_base:>7.4f} {'--':>7} {'--':>7} "
              f"{e_base:>+8.4f} {'--':>8} {'--':>8} {null_b:>7} {'--':>7}")
