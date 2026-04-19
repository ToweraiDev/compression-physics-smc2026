from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .csk import (
    compute_constraint_multiplicity_metrics,
    compute_heterogeneity_metrics,
    compute_saturation_metrics,
)
from .frontier import compute_gec0
from .paper5_pairing import fit_structure_battery


DEFAULT_LOW = 0.50
DEFAULT_HIGH = 0.85


def ensure_paper5_columns(
    df: pd.DataFrame,
    *,
    model_col: str | None = None,
    task_type_col: str | None = None,
    task_type_default: str = 'unknown',
    normalization_col: str | None = None,
    normalization_default: str = 'locked_global',
    intervention_col: str | None = None,
    intervention_default: str = 'baseline',
    temperature_col: str = 'temperature',
    seed_col: str = 'seed',
) -> pd.DataFrame:
    d = df.copy()
    if model_col and model_col in d.columns:
        d['model_id'] = d[model_col].astype(str)
    elif 'model_id' in d.columns:
        d['model_id'] = d['model_id'].astype(str)
    else:
        d['model_id'] = d['policy_id'].astype(str)

    if task_type_col and task_type_col in d.columns:
        d['task_type'] = d[task_type_col].astype(str)
    elif 'task_type' in d.columns:
        d['task_type'] = d['task_type'].astype(str)
    else:
        d['task_type'] = str(task_type_default)

    if normalization_col and normalization_col in d.columns:
        d['normalization_strategy'] = d[normalization_col].astype(str)
    elif 'normalization_strategy' in d.columns:
        d['normalization_strategy'] = d['normalization_strategy'].astype(str)
    else:
        d['normalization_strategy'] = str(normalization_default)

    if intervention_col and intervention_col in d.columns:
        d['intervention_id'] = d[intervention_col].astype(str)
    elif 'intervention_id' in d.columns:
        d['intervention_id'] = d['intervention_id'].astype(str)
    else:
        d['intervention_id'] = str(intervention_default)

    if temperature_col not in d.columns:
        d[temperature_col] = 0.0
    if seed_col not in d.columns:
        d[seed_col] = 0

    d[temperature_col] = pd.to_numeric(d[temperature_col], errors='coerce').fillna(0.0)
    d[seed_col] = pd.to_numeric(d[seed_col], errors='coerce').fillna(0).astype(int)
    d['temp_seed_id'] = d[temperature_col].astype(str) + '::' + d[seed_col].astype(str)
    d['raw_eff'] = pd.to_numeric(d['Y'], errors='coerce') / pd.to_numeric(d['X'], errors='coerce')
    return d


def regime_label_from_s(s_mean_gec0: float, low: float = DEFAULT_LOW, high: float = DEFAULT_HIGH) -> str:
    if pd.isna(s_mean_gec0):
        return 'unknown'
    if s_mean_gec0 < low:
        return 'slack'
    if s_mean_gec0 > high:
        return 'saturated'
    return 'intermediate'


def compute_eps_decomposition(df_block: pd.DataFrame, *, temperature_col: str = 'temperature', seed_col: str = 'seed') -> dict[str, float]:
    d = df_block.copy()
    if 'raw_eff' not in d.columns:
        d['raw_eff'] = d['Y'].astype(float) / d['X'].astype(float)

    eps_total = float(np.var(d['raw_eff'].to_numpy(dtype=float))) if len(d) else float('nan')

    if temperature_col in d.columns and d[temperature_col].nunique() > 1:
        mu_by_temp = d.groupby(temperature_col)['raw_eff'].mean().to_numpy(dtype=float)
        eps_temp = float(np.var(mu_by_temp))
    else:
        eps_temp = float('nan')

    if seed_col in d.columns and d[seed_col].nunique() > 1:
        mu_by_seed = d.groupby(seed_col)['raw_eff'].mean().to_numpy(dtype=float)
        eps_seed = float(np.var(mu_by_seed))
    else:
        eps_seed = float('nan')

    denom = eps_total if np.isfinite(eps_total) and eps_total > 0 else float('nan')
    frac_temp = float(eps_temp / denom) if np.isfinite(eps_temp) and np.isfinite(denom) else float('nan')
    frac_seed = float(eps_seed / denom) if np.isfinite(eps_seed) and np.isfinite(denom) else float('nan')
    return {
        'eps_temp': eps_temp,
        'eps_seed': eps_seed,
        'eps_total': eps_total,
        'frac_temp': frac_temp,
        'frac_seed': frac_seed,
    }


def compute_block_summary(
    df_block: pd.DataFrame,
    *,
    cmax: float,
    task_col: str = 'task_id',
    seed_col: str = 'seed',
    temperature_col: str = 'temperature',
    low: float = DEFAULT_LOW,
    high: float = DEFAULT_HIGH,
) -> dict[str, float | str]:
    d = df_block.copy()
    gec0 = compute_gec0(d['Y'].astype(float).to_numpy(), d['X'].astype(float).to_numpy(), cmax=cmax)
    s_mean, s_frac95, s_slack = compute_saturation_metrics(gec0)
    h_task, h_within = compute_heterogeneity_metrics(d, task_col=task_col, seed_col=seed_col)

    if 'temp_seed_id' not in d.columns:
        d['temp_seed_id'] = d[temperature_col].astype(str) + '::' + d[seed_col].astype(str)
    mc_hs, mc_er, mc_sr = compute_constraint_multiplicity_metrics(d, row_col='temp_seed_id', task_col=task_col)
    eps = compute_eps_decomposition(d, temperature_col=temperature_col, seed_col=seed_col)
    return {
        'n_rows': int(len(d)),
        'S_mean_gec0_block': float(s_mean),
        'S_frac_gec0_ge_0_95_block': float(s_frac95),
        'S_mean_slack_block': float(s_slack),
        'Mc_spectral_entropy': float(mc_hs),
        'Mc_effective_rank': float(mc_er),
        'Mc_stable_rank': float(mc_sr),
        'H_task_cv_block': float(h_task),
        'H_within_task_var_block': float(h_within),
        **eps,
        'regime_block': regime_label_from_s(float(s_mean), low=low, high=high),
    }


def compute_micro_summary(
    df_micro: pd.DataFrame,
    *,
    cmax: float,
    transform: str = 'sqrt_odds',
    pairings: int = 25,
    pairing_seed: int = 123,
    permutations: int = 0,
    task_col: str = 'task_id',
    seed_col: str = 'seed',
    low: float = DEFAULT_LOW,
    high: float = DEFAULT_HIGH,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    d = df_micro.copy()
    gec0 = compute_gec0(d['Y'].astype(float).to_numpy(), d['X'].astype(float).to_numpy(), cmax=cmax)
    s_mean, s_frac95, s_slack = compute_saturation_metrics(gec0)
    h_task, h_within = compute_heterogeneity_metrics(d, task_col=task_col, seed_col=seed_col)

    raw_eff = d['Y'].astype(float) / d['X'].astype(float)
    mu = float(raw_eff.mean()) if len(d) else float('nan')
    if seed_col in d.columns and d[seed_col].nunique() > 1:
        seed_means = d.assign(raw_eff=raw_eff).groupby(seed_col)['raw_eff'].mean().to_numpy(dtype=float)
        raw_eff_seed_sd = float(np.std(seed_means, ddof=0))
    else:
        raw_eff_seed_sd = float('nan')

    battery, fit_df = fit_structure_battery(
        d,
        cmax=cmax,
        transform=transform,
        pairings=pairings,
        base_seed=pairing_seed,
        permutations=permutations,
    )

    out = {
        'n_rows': int(len(d)),
        'S_mean_gec0': float(s_mean),
        'S_frac_gec0_ge_0_95': float(s_frac95),
        'S_mean_slack': float(s_slack),
        'H_task_cv': float(h_task),
        'H_within_task_var': float(h_within),
        'raw_eff_mean': mu,
        'raw_eff_seed_sd': raw_eff_seed_sd,
        'regime': regime_label_from_s(float(s_mean), low=low, high=high),
        **battery,
    }
    return out, fit_df


def _pooled_sd(a: float, b: float, eps: float = 1e-12) -> float:
    vals = [v for v in (a, b) if np.isfinite(v)]
    if not vals:
        return float('nan')
    return float(np.sqrt(np.mean(np.square(vals)) + eps))


def compute_controllability_from_micro(
    micro_df: pd.DataFrame,
    *,
    temperature_col: str = 'temperature',
    mean_col: str = 'S_mean_gec0',
    seed_sd_col: str = 'raw_eff_seed_sd',
) -> dict[str, float]:
    d = micro_df.sort_values(temperature_col).copy()
    temps = d[temperature_col].to_numpy(dtype=float)
    mus = d[mean_col].to_numpy(dtype=float)
    sds = d[seed_sd_col].to_numpy(dtype=float)

    step_scores = []
    step_deltas = []
    for i in range(len(d) - 1):
        pooled = _pooled_sd(sds[i], sds[i + 1])
        delta = float(mus[i + 1] - mus[i])
        step_deltas.append(delta)
        if np.isfinite(pooled) and pooled > 0:
            step_scores.append(abs(delta) / pooled)

    if len(temps) >= 2:
        coef = np.polyfit(temps, mus, deg=1)
        pred = np.polyval(coef, temps)
        ss_res = float(np.sum((mus - pred) ** 2))
        ss_tot = float(np.sum((mus - np.mean(mus)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
        slope = float(coef[0])
    else:
        slope = float('nan')
        r2 = float('nan')

    if step_deltas:
        global_dir = np.sign(np.sum(step_deltas))
        if global_dir == 0:
            direction_consistency = float(np.mean([np.sign(dlt) == 0 for dlt in step_deltas]))
        else:
            direction_consistency = float(np.mean([np.sign(dlt) == global_dir for dlt in step_deltas]))
    else:
        direction_consistency = float('nan')

    return {
        'ctrl_gain_noise_mean': float(np.mean(step_scores)) if step_scores else float('nan'),
        'ctrl_gain_noise_max': float(np.max(step_scores)) if step_scores else float('nan'),
        'ctrl_slope': slope,
        'ctrl_r2': r2,
        'ctrl_direction_consistency': direction_consistency,
    }


def summarise_groups(micro_df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in micro_df.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: key for col, key in zip(group_cols, keys)}
        row.update(compute_controllability_from_micro(sub))
        row['n_temps'] = int(sub['temperature'].nunique()) if 'temperature' in sub.columns else int(len(sub))
        row['S_mean_gec0_group'] = float(sub['S_mean_gec0'].mean()) if 'S_mean_gec0' in sub.columns else float('nan')
        row['E_random_mean_group'] = float(sub['E_random_mean'].mean()) if 'E_random_mean' in sub.columns else float('nan')
        rows.append(row)
    return pd.DataFrame(rows)
