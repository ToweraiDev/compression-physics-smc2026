from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

@dataclass(frozen=True)
class FrontierSpec:
    """Frontier definition for a domain.

    Recommended for IEEE defensibility:
    - lock C_max on an out-of-sample *calibration* set
    - evaluate all test policies against that locked C_max
    - allow overshoot and handle it via an explicit audit

    Fields:
      name: identifier for the frontier (e.g., "locked_calib_v1")
      cmax: the locked C_max value (units: raw efficiency Y/X)
      source: free text describing how the frontier was computed
    """
    name: str
    cmax: float
    source: str

@dataclass(frozen=True)
class PolicySpec:
    """A policy is a controllable operating mode (a 'decision layer' setting).

    In LLM experiments, examples include:
      - temperature
      - top_p
      - max_tokens
      - best_of_n (plus verifier settings)

    Keep this as metadata; do *not* bake it into the metrics.
    """
    policy_id: str
    knobs: Dict[str, float | int | str]

@dataclass(frozen=True)
class FitResult:
    """Fit summary for metallic-vs-null evaluation on a slice."""
    n_rows: int
    n_pairs: int
    transform: str

    # metallic: t_{n+1} = k + beta/t_n
    k: float
    beta: float
    t_star: float  # stable fixed point in odds coordinates (positive root)

    # model comparison
    aic_metallic: float
    aic_null_const: float
    aic_null_slope: float
    delta_aic_vs_best_null: float  # best_null - metallic
    evidence_per_pair: float        # delta_aic_vs_best_null / n_pairs (recommended normalization)

    # basic diagnostics
    rmse_metallic: float
    rmse_best_null: float
    best_null: str  # "const" or "slope"

    # optional extras (filled when available)
    p_perm: Optional[float] = None
    notes: Optional[str] = None

@dataclass(frozen=True)
class CSKMetrics:
    """Operational proxies for CSK + regime coordinates.

    IMPORTANT: we treat M_c (constraint multiplicity coordinate) as a compound
    regime coordinate that loads on both heterogeneity (H) and degrees-of-freedom (D).
    That is intentional and avoids inconsistent labeling across papers.

    All fields are scalars computed from logged rows in a slice.
    """
    # Saturation / distance-to-ceiling coordinate
    S_mean_gec0: float
    S_frac_gec0_ge_0_95: float
    S_mean_slack: float  # E[1 - GEC0]

    # Constraint multiplicity coordinate (compound, derived from spectral entropy / effective rank)
    Mc_spectral_entropy: float
    Mc_effective_rank: float
    Mc_stable_rank: float

    # Heterogeneity (secondary, separate from Mc)
    H_task_cv: float        # coefficient of variation across tasks (policy-aggregated)
    H_within_task_var: float # average variance across replicates within task (if available)

    # Recombination / recomposition (steering knob strength)
    R_cost_expansion: float  # X_total / X_baseline (define baseline per experiment)
    R_selection_gain: float  # (Y_per_X)_steered / (Y_per_X)_baseline  (optional/approx)

    # Environment / noise / disturbance
    E_seed_var: float        # variance across replicate seeds (if available)
    E_disturbance_level: float  # e.g., temperature or injected noise amplitude (if available)

    # optional metadata
    notes: Optional[str] = None
