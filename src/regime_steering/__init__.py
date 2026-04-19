"""Compression Physics: Efficiency Engineering via Regime Steering.

This package is intentionally lightweight: it provides the measurement primitives
(GEC0, odds transform, pair-and-merge transitions), model fitting (metallic vs nulls),
and regime coordinates (CSK operational proxies) needed to reproduce the IEEE SMC
experiments described in the companion paper outline.

The guiding design principle: everything that influences results is explicit in data.
"""

from .types import FitResult, CSKMetrics, PolicySpec, FrontierSpec
from .frontier import compute_gec0, lock_frontier_from_calibration, audit_frontier_overshoot
from .metallic_odds import fit_metallic_vs_nulls
from .csk import compute_csk_metrics
from .phase_space import build_phase_space_map

# Paper 5 overlay modules
from .paper5_pairing import pair_and_merge_random_disjoint, fit_structure_battery
from .paper5_csk import (
    ensure_paper5_columns,
    compute_block_summary,
    compute_micro_summary,
    compute_eps_decomposition,
    compute_controllability_from_micro,
    regime_label_from_s,
    summarise_groups,
)
from .paper5_artifacts import ensure_dir, write_run_metadata, write_artifact_manifest

__all__ = [
    "FitResult",
    "CSKMetrics",
    "PolicySpec",
    "FrontierSpec",
    "compute_gec0",
    "lock_frontier_from_calibration",
    "audit_frontier_overshoot",
    "fit_metallic_vs_nulls",
    "compute_csk_metrics",
    "build_phase_space_map",
    # Paper 5
    "pair_and_merge_random_disjoint",
    "fit_structure_battery",
    "ensure_paper5_columns",
    "compute_block_summary",
    "compute_micro_summary",
    "compute_eps_decomposition",
    "compute_controllability_from_micro",
    "regime_label_from_s",
    "summarise_groups",
    "ensure_dir",
    "write_run_metadata",
    "write_artifact_manifest",
]
