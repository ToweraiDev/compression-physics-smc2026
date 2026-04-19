#!/usr/bin/env python
"""
Paper 5 Figure: Three-Domain Phase Space Map.

Shows model-level (S, E) coordinates across three LLM domains plus E.coli,
revealing the regime landscape:
  - Code: intermediate band (S≈0.73–0.87), Llama positive E
  - Summ: deep slack (S≈0.21–0.47), all negative E
  - QA: fully saturated (S≈1.0), degenerate
  - E.coli: slack/intermediate border (S≈0.42–0.50), biological control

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
from matplotlib.patches import Patch
from adjustText import adjust_text

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from regime_steering.frontier import compute_gec0, lock_frontier_from_calibration, soft_clamp_gec0
from regime_steering.paper5_pairing import pair_and_merge_random_disjoint
from regime_steering.metallic_odds import fit_metallic_vs_nulls

ART = ROOT / "artifacts" / "paper5"
OUT = ART / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TRANSFORM   = "odds"
CLAMP_EPS   = 1e-9
N_PAIRINGS  = 50
BASE_SEED   = 42


def compute_model_E(df, cmax):
    """Compute S and E for a data block using locked config."""
    y = df["Y"].values.astype(float)
    x = df["X"].values.astype(float)
    gec0 = compute_gec0(y, x, cmax)
    gec0_c = soft_clamp_gec0(gec0, upper=1.0, eps=CLAMP_EPS)
    s_mean = float(np.mean(gec0_c))

    es = []
    for j in range(N_PAIRINGS):
        try:
            t_n, t_np1, _ = pair_and_merge_random_disjoint(
                df, cmax=cmax, y_col="Y", x_col="X",
                transform=TRANSFORM, clamp=True, clamp_eps=CLAMP_EPS,
                rng_seed=BASE_SEED + j,
            )
            result = fit_metallic_vs_nulls(t_n, t_np1)
            es.append(result.evidence_per_pair)
        except Exception:
            continue

    if not es:
        return None
    return {"S_mean": s_mean, "E_mean": float(np.mean(es)), "E_sd": float(np.std(es))}


# ── Load pre-computed code + summ model-level E ────────────────────────
df_ml = pd.read_csv(ART / "model_level_E" / "model_level_E_results.csv")
# Keep baselines only for the main phase space map
df_code = df_ml[(df_ml["domain"] == "code") & (df_ml["intervention_id"] == "baseline")].copy()
df_summ = df_ml[(df_ml["domain"] == "summ") & (df_ml["intervention_id"] == "baseline")].copy()

# Also get Llama system_concise as the intervention highlight
df_code_interv = df_ml[
    (df_ml["domain"] == "code") & (df_ml["intervention_id"] == "system_concise")
].copy()

# ── Compute E.coli model-level results ─────────────────────────────────
print("Computing E.coli model-level E...")
ecoli_log = pd.read_csv(ROOT / "data" / "ecoli_27C_log.csv")
ecoli_calib = pd.read_csv(ROOT / "data" / "ecoli_27C_calib.csv")
ecoli_frontier = lock_frontier_from_calibration(ecoli_calib)
ecoli_cmax = ecoli_frontier["__global__"].cmax
print(f"  E.coli C_max = {ecoli_cmax:.6f}")

ecoli_results = []
for pos_id, block in ecoli_log.groupby("policy_id"):
    block = block.reset_index(drop=True)
    if len(block) < 20:
        continue
    res = compute_model_E(block, ecoli_cmax)
    if res:
        res["model_id"] = pos_id
        ecoli_results.append(res)
        print(f"  {pos_id}: S={res['S_mean']:.3f}, E={res['E_mean']:+.3f} (n={len(block)})")

df_ecoli = pd.DataFrame(ecoli_results)

# ── Figure ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(9, 6.5))

# Regime bands
ax.axvspan(0.0, 0.50, alpha=0.06, color="#D62728", zorder=0)  # slack
ax.axvspan(0.50, 0.90, alpha=0.06, color="#2CA02C", zorder=0)  # intermediate
ax.axvspan(0.90, 1.05, alpha=0.06, color="#1F77B4", zorder=0)  # saturated

ax.axvline(x=0.50, color="#CCCCCC", linestyle="--", linewidth=0.8)
ax.axvline(x=0.90, color="#CCCCCC", linestyle="--", linewidth=0.8)

# Zero-evidence line
ax.axhline(y=0, color="black", linewidth=0.6, alpha=0.3, zorder=1)

# Collect all label texts for adjust_text
all_texts = []
all_x = []
all_y = []

# ── Plot code baselines (circles) ─────────────────────────────────────
for _, row in df_code.iterrows():
    short = row["model_id"].split("::")[-1]
    is_llama = "llama" in short.lower()
    color = "#D62728" if is_llama else "#1F77B4"
    size = 120 if is_llama else 80

    ax.scatter(row["S_mean"], row["E_mean"], color=color, s=size,
               marker="o", edgecolors="white", linewidth=0.8, zorder=5, alpha=0.9)

    txt = ax.text(row["S_mean"], row["E_mean"], short,
                  fontsize=6.5, color=color, alpha=0.8, zorder=10)
    all_texts.append(txt)
    all_x.append(row["S_mean"])
    all_y.append(row["E_mean"])

# ── Plot code interventions (diamonds, lighter) ───────────────────────
for _, row in df_code_interv.iterrows():
    short = row["model_id"].split("::")[-1]
    is_llama = "llama" in short.lower()
    color = "#D62728" if is_llama else "#7FBBDB"
    size = 90 if is_llama else 55

    ax.scatter(row["S_mean"], row["E_mean"], color=color, s=size,
               marker="D", edgecolors="white", linewidth=0.8, zorder=5, alpha=0.6)

    if is_llama:
        # Draw arrow from baseline to intervention
        base_row = df_code[df_code["model_id"] == row["model_id"]]
        if not base_row.empty:
            bx, by = base_row.iloc[0]["S_mean"], base_row.iloc[0]["E_mean"]
            ax.annotate("", xy=(row["S_mean"], row["E_mean"]),
                        xytext=(bx, by),
                        arrowprops=dict(arrowstyle="->", color="#D62728", lw=1.5, alpha=0.5))
            txt = ax.text(row["S_mean"] - 0.07, row["E_mean"] + 0.12,
                          "system_concise",
                          fontsize=6.5, color="#D62728", alpha=0.7, style="italic", zorder=10)
            all_texts.append(txt)
            all_x.append(row["S_mean"])
            all_y.append(row["E_mean"])

# ── Plot summ baselines (squares) ─────────────────────────────────────
for _, row in df_summ.iterrows():
    short = row["model_id"].split("::")[-1]
    ax.scatter(row["S_mean"], row["E_mean"], color="#FF7F0E", s=70,
               marker="s", edgecolors="white", linewidth=0.8, zorder=5, alpha=0.85)
    txt = ax.text(row["S_mean"], row["E_mean"], short,
                  fontsize=5.5, color="#FF7F0E", alpha=0.7, zorder=10)
    all_texts.append(txt)
    all_x.append(row["S_mean"])
    all_y.append(row["E_mean"])

# ── Plot E.coli positions (stars) ─────────────────────────────────────
if not df_ecoli.empty:
    for _, row in df_ecoli.iterrows():
        ax.scatter(row["S_mean"], row["E_mean"], color="#9467BD", s=50,
                   marker="*", edgecolors="white", linewidth=0.3, zorder=4, alpha=0.7)

# ── QA degenerate zone annotation ─────────────────────────────────────
# QA is all S≈1.0 with degenerate E — show as annotated region
ax.annotate("QA (degenerate)\n$S \\approx 1.0$",
            xy=(0.97, 0.0), fontsize=9, color="#888888",
            ha="center", va="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEEEEE",
                      edgecolor="#CCCCCC", alpha=0.8))

# ── Regime labels ─────────────────────────────────────────────────────
ax.text(0.25, -2.3, "SLACK", fontsize=12, color="#D62728", alpha=0.25,
        ha="center", fontweight="bold")
ax.text(0.70, -2.3, "INTERMEDIATE", fontsize=12, color="#2CA02C", alpha=0.25,
        ha="center", fontweight="bold")
ax.text(0.97, -2.3, "SAT.", fontsize=10, color="#1F77B4", alpha=0.25,
        ha="center", fontweight="bold")

# Green shading for E > 0 region
ax.axhspan(0, 3.0, alpha=0.03, color="green", zorder=0)
ax.text(0.52, 1.6, "metallic structure\ndetectable ($E > 0$)",
        fontsize=8, color="#2CA02C", alpha=0.5, style="italic")

# ── Legend ─────────────────────────────────────────────────────────────
legend_elements = [
    plt.scatter([], [], color="#1F77B4", s=80, marker="o", label="Code baseline"),
    plt.scatter([], [], color="#D62728", s=120, marker="o", label="Code baseline (Llama)"),
    plt.scatter([], [], color="#7FBBDB", s=55, marker="D", label="Code + system_concise"),
    plt.scatter([], [], color="#FF7F0E", s=70, marker="s", label="Summ baseline"),
    plt.scatter([], [], color="#9467BD", s=50, marker="*", label="E. coli positions"),
]
ax.legend(handles=legend_elements, fontsize=8, loc="upper left",
          framealpha=0.9, edgecolor="#CCCCCC")

# ── Axes ──────────────────────────────────────────────────────────────
ax.set_xlabel("Saturation  $S = \\mathbb{E}[\\mathrm{GEC}_0]$", fontsize=12)
ax.set_ylabel("Structural Evidence  $E$  (per pair)", fontsize=12)
ax.set_title("Phase Space Map: Three-Domain Regime Landscape", fontsize=13, fontweight="bold")
ax.set_xlim(0.05, 1.05)
ax.set_ylim(-2.6, 2.0)
ax.grid(alpha=0.10)

# Auto-repel overlapping labels
adjust_text(all_texts, x=all_x, y=all_y, ax=ax,
            arrowprops=dict(arrowstyle="-", color="gray", alpha=0.4, lw=0.5),
            expand_points=(1.8, 1.8), force_text=(0.8, 1.0),
            force_points=(0.5, 0.5), ensure_inside_axes=True)

plt.tight_layout()

# ── Save ──────────────────────────────────────────────────────────────
out_png = OUT / "fig_phase_space.png"
out_pdf = OUT / "fig_phase_space.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print(f"\nSaved: {out_png}")
print(f"Saved: {out_pdf}")
plt.close()
