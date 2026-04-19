# Reproducibility Kit: Paper 5 (IEEE SMC 2026)

**Efficiency Engineering via Regime Steering: Domain-Local Frontier Normalization and Composable Regime Diagnostics for LLM Systems**

This kit regenerates every artifact (CSV tables, figures) from raw data with a single command.

---

## 1. Prerequisites

- **Python >= 3.10**
- Required packages:

```
pip install -r requirements.txt
```

| Package      | Version | Purpose                            |
|--------------|---------|------------------------------------|
| numpy        | >= 1.24 | Array operations, random seeds     |
| pandas       | >= 2.0  | Data loading and aggregation       |
| matplotlib   | >= 3.7  | All figure rendering               |
| adjustText   | any     | Label repulsion (Figure 1 only)    |

## 2. Quick Start

```bash
cd regime_steering_kit_v2/

# Full regeneration (analysis CSVs + figures + verification)
python reproduce_paper5.py

# Verify existing artifacts only (no regeneration)
python reproduce_paper5.py --verify

# Regenerate figures only (skip CSV analysis steps)
python reproduce_paper5.py --figures
```

Output log: `artifacts/paper5/reproduce.log`

## 3. Directory Layout

```
regime_steering_kit_v2/
├── reproduce_paper5.py             Orchestrator (this kit)
├── README_REPRODUCIBILITY.md       This file
├── requirements.txt                Python dependencies
├── pyproject.toml                  Package metadata
├── src/regime_steering/            Shared library (10 modules)
│   ├── frontier.py                 lock_frontier_from_calibration, compute_gec0
│   ├── metallic_odds.py            fit_metallic_vs_nulls
│   ├── paper5_pairing.py           pair_and_merge_random_disjoint
│   ├── paper5_csk.py               compute_block/micro_summary, regime_label
│   ├── slices.py                   odds/sqrt_odds transforms, spectral_entropy
│   ├── csk.py                      compute_csk_metrics (Mc, S, H, R, E)
│   ├── phase_space.py              build_phase_space_map
│   ├── paper5_artifacts.py         ensure_dir, write_run_metadata
│   ├── io.py                       load_log, validate_log_schema
│   └── types.py                    FitResult, CSKMetrics dataclasses
├── data/                           Raw input CSVs (see Section 4)
├── experiments/paper5/             Analysis + figure scripts
├── artifacts/paper5/               Generated outputs
│   ├── MANIFEST.json               Machine-readable artifact spec
│   ├── model_level_E/              Model-level S and E tables
│   ├── self_similarity/            Scale nesting, parameter stability
│   ├── upward_steering/            Upward steering results
│   └── figures/                    5 PDFs + 5 PNGs
└── paper/
    ├── ieee_smc_paper.tex          LaTeX source
    ├── references.bib              Bibliography
    └── figures/                    Copies of artifact PDFs for compilation
```

## 4. Input Data

Six CSV files in `data/` are required. The orchestrator validates their existence and row counts before running.

| File | Rows | Description |
|------|------|-------------|
| `p5_wave2_code_with_intervention.csv` | 10,000 | Code-domain LLM evaluation logs: 6 models x 4 temps x (baseline + system_concise) |
| `p5_wave2_code_calib.csv` | 20 | Code-domain calibration set for frontier locking |
| `p5_wave2_summ_with_intervention.csv` | 16,000 | Summarization-domain LLM logs: 6 models + 5 upward-steering interventions |
| `p5_wave2_summ_calib.csv` | 20 | Summarization-domain calibration set for frontier locking |
| `ecoli_27C_log.csv` | 5,000 | E. coli growth dynamics at 27C (54 spatial positions, biological control) |
| `ecoli_27C_calib.csv` | 54 | E. coli calibration set for frontier locking |

**Schema**: Each log CSV contains columns `X` (cost/resource), `Y` (quality/outcome), plus metadata columns (`model_id`, `temperature`, `intervention_id`, `task_id`, etc.). Calibration CSVs contain the frontier-defining rows used to lock domain-local C_max.

## 5. Locked Configuration

All analysis scripts share these locked parameters (see `MANIFEST.json`):

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Transform | `odds` | Avoids inflation seen with sqrt_odds on structureless data (FPR < 2% vs > 95%) |
| Pairings | 50 | Random disjoint resamples for stability |
| Normalization | `domain_local` | Separate C_max per task domain, locked from calibration |
| Clamp epsilon | 1e-9 | Soft clamp to avoid division by zero |
| Regime boundaries | slack < 0.50 < intermediate < 0.90 < saturated | Three-regime taxonomy |

## 6. Pipeline Steps

The orchestrator runs scripts in dependency order. Analysis CSVs must exist before figures can reference them.

### Analysis Steps (CSV generation)

| Step | Script | Outputs | Paper Sections |
|------|--------|---------|----------------|
| 1 | `p5_model_level_E.py` | `model_level_E/model_level_E_results.csv` (20 rows, 18 cols), `model_level_E/S_by_temperature.csv` (80 rows, 8 cols) | Table 2, Exp 1-3, Abstract |
| 2 | `p5_self_similarity.py` | `self_similarity/scale_nesting.csv` (30 rows), `parameter_stability.csv` (1 row), `task_difficulty_nesting.csv` (6 rows), `cross_model_nesting.csv` (24 rows) | Exp 5, Figure 5 |
| 3 | `p5_analyze_upward.py` | `upward_steering/upward_steering_results.csv` (18 rows, 14 cols) | Exp 4, Figure 4 |

### Figure Steps

| Figure | Script | Output Files | Paper Figure |
|--------|--------|-------------|--------------|
| Phase space map | `p5_fig_phase_space.py` | `fig_phase_space.pdf/.png` | Figure 1 |
| Metallic scatter | `p5_fig_metallic_scatter.py` | `fig_metallic_scatter.pdf/.png` | Figure 2 |
| Code steering | `p5_fig_code_steering.py` | `fig_code_steering.pdf/.png` | Figure 3 |
| Upward steering | `p5_fig_upward_steering.py` | `fig_upward_steering.pdf/.png` | Figure 4 |
| Composability | `p5_fig_composability.py` | `fig_composability.pdf/.png` | Figure 5 |

## 7. Verification

After regeneration, the orchestrator:

1. **Row/column counts**: Checks every CSV against `MANIFEST.json` expected dimensions
2. **Figure existence**: Confirms all 5 PDFs and 5 PNGs were produced
3. **Spot-check paper numbers**: Validates key values cited in the paper:
   - Llama code baseline: S = 0.874, E = +0.71
   - Llama system_concise: S = 0.809, E = +1.27
   - Bootstrap parameters: k = 14.9, t* = 9.26
   - Upward steering range: min dS = -0.37, max dS = -0.03

Run verification only (no regeneration):

```bash
python reproduce_paper5.py --verify
```

## 8. Paper Numbers Crosswalk

Key numbers in the paper and where they come from:

| Paper Claim | Value | Source File | Column/Row |
|-------------|-------|-------------|------------|
| Llama code S (baseline) | 0.874 | `model_level_E_results.csv` | model_id contains "llama", intervention=baseline, domain=code, S_mean |
| Llama code E (baseline) | +0.708 | same | E_mean |
| Llama code S (system_concise) | 0.809 | same | intervention=system_concise |
| Llama code E (system_concise) | +1.272 | same | E_mean |
| GPT-4.1 code S (baseline) | ~0.767 | same | model_id contains "gpt-4.1" |
| Summ baseline S range | 0.32-0.47 | same | domain=summ, intervention=baseline |
| Upward dS range | -0.37 to -0.03 | `upward_steering_results.csv` | computed: intervention S - baseline S |
| Bootstrap k | 14.9 | `parameter_stability.csv` | k_mean |
| Bootstrap t* | 9.26 | same | t_star_mean |
| Metallic beta | -51.9 | `model_level_E_results.csv` | beta_mean (Llama code baseline) |
| Cost expansion (fewshot_3) | 4.8-6.0x | `upward_steering_results.csv` | mean_X ratio |

## 9. Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: regime_steering` | Run from `regime_steering_kit_v2/` root, or `pip install -e .` |
| `ImportError: adjustText` | `pip install adjustText` (only needed for Figure 1) |
| `FileNotFoundError` on data CSV | Ensure all 6 input CSVs are in `data/` (see Section 4) |
| Figures look different | Matplotlib version differences may cause minor rendering variation; numerical results are deterministic |
| `reproduce.log` shows FAIL | Check the log for which step failed and its stderr output |
