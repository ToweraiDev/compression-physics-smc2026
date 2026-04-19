from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from .frontier import compute_gec0, soft_clamp_gec0
from .metallic_odds import fit_metallic_vs_nulls
from .slices import pair_and_merge_transitions, transform_gec0_to_t


def _random_pair_index(n: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(n, dtype=int)
    rng.shuffle(idx)
    n_even = (n // 2) * 2
    if n_even < 2:
        raise ValueError('Need at least 2 rows to form a pair.')
    return idx[:n_even].reshape(-1, 2)


def pair_and_merge_random_disjoint(
    df: pd.DataFrame,
    *,
    cmax: float,
    y_col: str = 'Y',
    x_col: str = 'X',
    transform: str = 'sqrt_odds',
    clamp: bool = True,
    clamp_eps: float = 1e-9,
    rng_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = df[y_col].astype(float).to_numpy()
    x = df[x_col].astype(float).to_numpy()
    gec0 = compute_gec0(y, x, cmax=cmax)
    if clamp:
        gec0_use = soft_clamp_gec0(gec0, upper=1.0, eps=clamp_eps)
    else:
        gec0_use = gec0

    t = transform_gec0_to_t(gec0_use, transform=transform, eps=clamp_eps)
    pairs = _random_pair_index(len(df), np.random.default_rng(int(rng_seed)))

    t_n = 0.5 * (t[pairs[:, 0]] + t[pairs[:, 1]])
    y_m = y[pairs[:, 0]] + y[pairs[:, 1]]
    x_m = x[pairs[:, 0]] + x[pairs[:, 1]]
    gec0_m = compute_gec0(y_m, x_m, cmax=cmax)
    if clamp:
        gec0_m = soft_clamp_gec0(gec0_m, upper=1.0, eps=clamp_eps)
    t_np1 = transform_gec0_to_t(gec0_m, transform=transform, eps=clamp_eps)
    return t_n, t_np1, pairs


def _fit_one_variant(
    df_slice: pd.DataFrame,
    *,
    cmax: float,
    transform: str,
    variant: str,
    rng_seed: int,
    permutations: int,
) -> dict[str, Any]:
    if variant == 'random_disjoint':
        t_n, t_np1, _ = pair_and_merge_random_disjoint(
            df_slice,
            cmax=cmax,
            transform=transform,
            rng_seed=rng_seed,
        )
    elif variant == 'original':
        t_n, t_np1, _ = pair_and_merge_transitions(
            df_slice,
            cmax=cmax,
            transform=transform,
            clamp=True,
            sort_by='original',
        )
    elif variant == 'gec0_sorted':
        t_n, t_np1, _ = pair_and_merge_transitions(
            df_slice,
            cmax=cmax,
            transform=transform,
            clamp=True,
            sort_by='gec0',
        )
    else:
        raise ValueError(f'Unknown variant: {variant}')

    if len(t_n) < 5:
        raise ValueError('Need at least 5 transition pairs for stable AIC comparisons.')

    fit = fit_metallic_vs_nulls(
        t_n,
        t_np1,
        transform=transform,
        permutations=permutations,
        rng_seed=rng_seed,
    )
    row = asdict(fit)
    row['variant'] = variant
    row['rng_seed'] = int(rng_seed)
    return row


def fit_structure_battery(
    df_slice: pd.DataFrame,
    *,
    cmax: float,
    transform: str = 'sqrt_odds',
    pairings: int = 25,
    base_seed: int = 0,
    permutations: int = 0,
    include_deterministic_variants: bool = True,
) -> tuple[dict[str, float], pd.DataFrame]:
    rows: list[dict[str, Any]] = []

    if include_deterministic_variants:
        for variant in ('original', 'gec0_sorted'):
            try:
                rows.append(
                    _fit_one_variant(
                        df_slice,
                        cmax=cmax,
                        transform=transform,
                        variant=variant,
                        rng_seed=base_seed,
                        permutations=permutations,
                    )
                )
            except Exception:
                continue

    for j in range(int(pairings)):
        seed = int(base_seed) + j
        try:
            rows.append(
                _fit_one_variant(
                    df_slice,
                    cmax=cmax,
                    transform=transform,
                    variant='random_disjoint',
                    rng_seed=seed,
                    permutations=permutations,
                )
            )
        except Exception:
            continue

    fit_df = pd.DataFrame(rows)
    if fit_df.empty:
        return {
            'n_pairs_est': 0.0,
            'E_random_mean': float('nan'),
            'E_random_sd': float('nan'),
            'k_random_mean': float('nan'),
            'k_random_sd': float('nan'),
            'beta_random_mean': float('nan'),
            'beta_random_sd': float('nan'),
            't_star_random_mean': float('nan'),
            't_star_random_sd': float('nan'),
            'E_original': float('nan'),
            'E_gec0_sorted': float('nan'),
            'E_variant_range': float('nan'),
        }, fit_df

    rand = fit_df[fit_df['variant'] == 'random_disjoint'].copy()
    det = fit_df[fit_df['variant'] != 'random_disjoint'].copy()

    out = {
        'n_pairs_est': float(rand['n_pairs'].median()) if not rand.empty else float(fit_df['n_pairs'].median()),
        'E_random_mean': float(rand['evidence_per_pair'].mean()) if not rand.empty else float('nan'),
        'E_random_sd': float(rand['evidence_per_pair'].std(ddof=0)) if len(rand) > 0 else float('nan'),
        'k_random_mean': float(rand['k'].mean()) if not rand.empty else float('nan'),
        'k_random_sd': float(rand['k'].std(ddof=0)) if len(rand) > 0 else float('nan'),
        'beta_random_mean': float(rand['beta'].mean()) if not rand.empty else float('nan'),
        'beta_random_sd': float(rand['beta'].std(ddof=0)) if len(rand) > 0 else float('nan'),
        't_star_random_mean': float(rand['t_star'].mean()) if not rand.empty else float('nan'),
        't_star_random_sd': float(rand['t_star'].std(ddof=0)) if len(rand) > 0 else float('nan'),
        'E_original': float(det.loc[det['variant'] == 'original', 'evidence_per_pair'].iloc[0]) if (det['variant'] == 'original').any() else float('nan'),
        'E_gec0_sorted': float(det.loc[det['variant'] == 'gec0_sorted', 'evidence_per_pair'].iloc[0]) if (det['variant'] == 'gec0_sorted').any() else float('nan'),
    }

    e_values = fit_df['evidence_per_pair'].dropna().to_numpy(dtype=float)
    out['E_variant_range'] = float(e_values.max() - e_values.min()) if e_values.size else float('nan')
    return out, fit_df
