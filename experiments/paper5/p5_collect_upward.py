#!/usr/bin/env python
"""Paper 5 Upward Steering Collection: few-shot, scaffolded, max_tokens ladder.

Collects summarization data for upward-steering interventions on 3 models.
Extends the wave 2 collection framework with new intervention types.

Usage:
  # Dry run (see call plan):
  python experiments/paper5/p5_collect_upward.py --dry_run

  # Full collection (resume-safe):
  python experiments/paper5/p5_collect_upward.py --resume

  # Single intervention:
  python experiments/paper5/p5_collect_upward.py --intervention fewshot_1 --resume

  # Single model:
  python experiments/paper5/p5_collect_upward.py --models mistral::mistral-small-latest --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# ── Force IPv4 ─────────────────────────────────────────────────────────────
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

# ── Load API keys ──────────────────────────────────────────────────────────
def _load_ps_env(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("$env:") and "=" in line:
                rest = line[5:]
                key, _, val = rest.partition("=")
                os.environ[key.strip()] = val.strip().strip('"').strip("'")

_ENV_PATH = os.path.join(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3", ".env")
_load_ps_env(_ENV_PATH)

# ── Import benchmark harness ──────────────────────────────────────────────
HARNESS_DIR = Path(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3\scripts")
sys.path.insert(0, str(HARNESS_DIR))

from run_llm_gec_benchmark import (
    call_model,
    estimate_tokens,
    get_api_key,
    load_providers,
    load_tasks,
    score_usefulness_task_aware,
)

# Reuse the system-message call shims from wave2 collector
WAVE2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WAVE2_DIR))
from p5_collect_wave2 import call_model_with_system

# ── Constants ──────────────────────────────────────────────────────────────

UPWARD_MODELS = [
    ("openai", "gpt-4.1"),
    ("cohere", "command-r-08-2024"),
    ("mistral", "mistral-small-latest"),
]

TASKS_CSV = str(Path(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3") / "llm_tasks_v2.csv")
PROVIDERS_YAML = str(Path(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3") / "config" / "providers.yaml")

WAVE2_COLUMNS = [
    "policy_id", "task_id", "seed", "Y", "X", "temperature",
    "max_tokens", "best_of_n",
    "task_type", "model_id", "intervention_id",
    "draw_id", "selected",
    "input_tokens", "output_tokens", "latency_s",
    "provider", "model",
    "normalization_strategy",
]

# ── Intervention definitions ───────────────────────────────────────────────

# System messages
SYSTEM_SCAFFOLDED = (
    "You are a precise summarization assistant. Follow this structure:\n"
    "1. Identify the main subject/entity\n"
    "2. Identify the key action or event\n"
    "3. Include critical context (who, what, where, why)\n"
    "4. Produce one clear sentence that captures all essential information\n"
    "Be specific and factual. Avoid filler words."
)

# Few-shot examples (domain-appropriate for summarization tasks)
# These are generic summarization demonstrations, not from the actual task set
FEWSHOT_EXAMPLES = [
    {
        "input": "Summarize the following: A major tech company announced layoffs "
                 "affecting 12000 employees across its cloud and advertising divisions "
                 "citing economic headwinds and a shift toward AI investments",
        "output": "A major tech company laid off 12000 workers in cloud and advertising "
                  "to redirect resources toward AI amid economic concerns."
    },
    {
        "input": "Summarize the following: The city council voted 7-2 to approve a new "
                 "public transit expansion plan that would add three light rail lines "
                 "connecting suburban neighborhoods to the downtown core with construction "
                 "expected to begin next spring",
        "output": "The city council approved a three-line light rail expansion connecting "
                  "suburbs to downtown with construction starting next spring."
    },
    {
        "input": "Summarize the following: Researchers published findings showing that a "
                 "new class of antibiotics derived from soil bacteria can effectively "
                 "treat drug-resistant infections in laboratory tests raising hope for "
                 "combating the growing antimicrobial resistance crisis",
        "output": "Soil-derived antibiotics showed effectiveness against drug-resistant "
                  "infections in lab tests offering a potential solution to antimicrobial resistance."
    },
]


def build_fewshot_prompt(original_prompt: str, n_examples: int) -> str:
    """Prepend n few-shot examples to the original prompt."""
    examples = FEWSHOT_EXAMPLES[:n_examples]
    parts = []
    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}:")
        parts.append(f"Task: {ex['input']}")
        parts.append(f"Response: {ex['output']}")
        parts.append("")
    parts.append("Now complete this task:")
    parts.append(original_prompt)
    return "\n".join(parts)


# Intervention configs
INTERVENTIONS = {
    "fewshot_1": {
        "system_msg": None,
        "fewshot_n": 1,
        "max_tokens_override": None,
    },
    "fewshot_3": {
        "system_msg": None,
        "fewshot_n": 3,
        "max_tokens_override": None,
    },
    "system_scaffolded": {
        "system_msg": SYSTEM_SCAFFOLDED,
        "fewshot_n": 0,
        "max_tokens_override": None,
    },
    "max_tokens_64": {
        "system_msg": None,
        "fewshot_n": 0,
        "max_tokens_override": 64,
    },
    "max_tokens_128": {
        "system_msg": None,
        "fewshot_n": 0,
        "max_tokens_override": 128,
    },
}

ALL_INTERVENTION_IDS = list(INTERVENTIONS.keys())


# ── Resume helpers ────────────────────────────────────────────────────────

def load_existing_keys(csv_path: str) -> Set[Tuple]:
    keys: Set[Tuple] = set()
    if not os.path.exists(csv_path):
        return keys
    df = pd.read_csv(csv_path, dtype=str)
    for _, r in df.iterrows():
        keys.add((
            str(r.get("provider", "")),
            str(r.get("model", "")),
            str(r.get("task_id", "")),
            str(r.get("temperature", "")),
            str(r.get("seed", "")),
            str(r.get("intervention_id", "")),
            str(r.get("draw_id", "")),
        ))
    return keys


def make_key(provider, model, task_id, temperature, seed, intervention_id, draw_id) -> Tuple:
    return (provider, model, str(task_id), str(temperature), str(seed),
            intervention_id, str(draw_id))


# ── Single API call ───────────────────────────────────────────────────────

def make_one_call(
    provider: str, provider_cfg: Dict[str, Any], model: str,
    task_row: pd.Series, temperature: float, seed_idx: int,
    intervention_id: str, intervention_cfg: Dict[str, Any],
    max_retries: int = 3, retry_delay: float = 5.0,
) -> Dict[str, Any]:
    """Execute a single LLM API call with intervention-specific modifications."""
    prompt = str(task_row["prompt"])
    max_tokens = int(task_row.get("max_tokens", 256))
    task_type = str(task_row.get("task_type", "unknown"))
    task_id = str(task_row["task_id"])

    # Apply intervention modifications
    system_msg = intervention_cfg.get("system_msg")
    fewshot_n = intervention_cfg.get("fewshot_n", 0)
    mt_override = intervention_cfg.get("max_tokens_override")

    if fewshot_n > 0:
        prompt = build_fewshot_prompt(prompt, fewshot_n)

    if mt_override is not None:
        max_tokens = mt_override

    output_text = ""
    in_tok = estimate_tokens(prompt)
    out_tok = 0
    latency = 999.0

    for attempt in range(max_retries):
        try:
            if system_msg:
                output_text, in_tok, out_tok, latency = call_model_with_system(
                    provider, provider_cfg, model, prompt, system_msg,
                    max_tokens, temperature,
                )
            else:
                output_text, in_tok, out_tok, latency = call_model(
                    provider, provider_cfg, model, prompt,
                    max_tokens, temperature,
                )
            break
        except Exception as e:
            if attempt < max_retries - 1:
                status = None
                if hasattr(e, 'response') and e.response is not None:
                    status = e.response.status_code
                if status == 429:
                    wait = retry_delay * (2 ** attempt)
                    print(f"  [429] Rate limited, waiting {wait:.0f}s...")
                    time.sleep(wait)
                else:
                    time.sleep(retry_delay)
                continue
            else:
                print(f"  [ERR] {provider}/{model} task={task_id} temp={temperature} "
                      f"interv={intervention_id}: {e}")

    # Score using original task_row (reference is in there)
    Y = score_usefulness_task_aware(task_row, output_text)
    X = float(in_tok + out_tok)
    if X <= 0:
        X = 1.0

    frontier_id = f"{provider}::{model}"
    return {
        "policy_id": frontier_id,
        "task_id": task_id,
        "seed": seed_idx,
        "Y": round(float(Y), 6),
        "X": round(float(X), 2),
        "temperature": float(temperature),
        "max_tokens": max_tokens,
        "best_of_n": 1,
        "task_type": task_type,
        "model_id": frontier_id,
        "intervention_id": intervention_id,
        "draw_id": 0,
        "selected": False,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
        "latency_s": round(float(latency), 3),
        "provider": provider,
        "model": model,
        "normalization_strategy": "raw",
    }


# ── Main ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper 5 Upward Steering Collection")
    ap.add_argument("--intervention", default="all",
                     help=f"Intervention to run. Options: {ALL_INTERVENTION_IDS + ['all']}")
    ap.add_argument("--models", default=None,
                     help="Comma-separated provider::model pairs. Default: 3 upward-steering models.")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--temperatures", default="0.2,0.4,0.8,1.0")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "data"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_retries", type=int, default=3)
    ap.add_argument("--retry_delay", type=float, default=5.0)
    ap.add_argument("--rate_limit_delay", type=float, default=0.5)
    ap.add_argument("--dry_run", action="store_true")
    return ap.parse_args()


def resolve_models(args) -> List[Tuple[str, str]]:
    if args.models:
        pairs = []
        for m in args.models.split(","):
            m = m.strip()
            if "::" in m:
                p, mdl = m.split("::", 1)
                pairs.append((p, mdl))
        return pairs
    return UPWARD_MODELS


def resolve_interventions(args) -> Dict[str, Dict]:
    if args.intervention == "all":
        return INTERVENTIONS
    if args.intervention in INTERVENTIONS:
        return {args.intervention: INTERVENTIONS[args.intervention]}
    raise ValueError(f"Unknown intervention: {args.intervention}. "
                     f"Options: {ALL_INTERVENTION_IDS + ['all']}")


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    providers_cfg = load_providers(PROVIDERS_YAML)
    tasks_df = load_tasks(TASKS_CSV)
    tasks_df = tasks_df[tasks_df["task_type"] == "summary"].reset_index(drop=True)
    temperatures = [float(t) for t in args.temperatures.split(",") if t.strip()]
    models = resolve_models(args)
    interventions = resolve_interventions(args)

    n_seeds = args.seeds
    total_calls = len(models) * len(interventions) * len(tasks_df) * len(temperatures) * n_seeds

    print(f"Upward Steering Collection Plan:")
    print(f"  Models:        {len(models)} ({', '.join(f'{p}::{m}' for p, m in models)})")
    print(f"  Tasks:         {len(tasks_df)} (summary)")
    print(f"  Temperatures:  {temperatures}")
    print(f"  Interventions: {list(interventions.keys())}")
    print(f"  Seeds:         {n_seeds}")
    print(f"  Total calls:   {total_calls:,}")
    est_hours = total_calls * args.rate_limit_delay / 3600
    print(f"  Est. time:     {est_hours:.1f} hours at {args.rate_limit_delay}s/call")
    print()

    if args.dry_run:
        print("[DRY RUN] No API calls made.")
        # Show per-intervention breakdown
        per_interv = len(models) * len(tasks_df) * len(temperatures) * n_seeds
        for iid in interventions:
            print(f"  {iid}: {per_interv:,} calls -> ~{per_interv // len(models):,} rows/model")
        return

    out_path = os.path.join(args.out_dir, "p5_wave2_summ_upward.csv")

    # Resume support
    existing_keys: Set[Tuple] = set()
    if args.resume:
        existing_keys = load_existing_keys(out_path)
        print(f"[RESUME] Loaded {len(existing_keys)} existing keys from {out_path}")

    file_exists = os.path.exists(out_path) and os.path.getsize(out_path) > 0
    f = open(out_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=WAVE2_COLUMNS)
    if not file_exists:
        writer.writeheader()
        f.flush()

    completed = 0
    skipped = 0
    start_time = time.time()

    try:
        for provider, model in models:
            if provider not in providers_cfg:
                print(f"[WARN] Provider '{provider}' not in providers.yaml, skipping.")
                continue
            pcfg = providers_cfg[provider]

            for iid, icfg in interventions.items():
                print(f"\n--- {provider}::{model} | {iid} ---")

                for _, task_row in tasks_df.iterrows():
                    tid = str(task_row["task_id"])

                    for temp in temperatures:
                        for seed_idx in range(n_seeds):
                            key = make_key(provider, model, tid, temp, seed_idx, iid, 0)
                            if key in existing_keys:
                                skipped += 1
                                continue

                            rec = make_one_call(
                                provider, pcfg, model, task_row, temp,
                                seed_idx, iid, icfg,
                                max_retries=args.max_retries,
                                retry_delay=args.retry_delay,
                            )
                            writer.writerow(rec)
                            f.flush()
                            completed += 1
                            time.sleep(args.rate_limit_delay)

                            # Progress
                            total_done = completed + skipped
                            if completed > 0 and completed % 200 == 0:
                                elapsed = time.time() - start_time
                                rate = completed / elapsed if elapsed > 0 else 0
                                remaining = total_calls - total_done
                                eta_m = remaining / rate / 60 if rate > 0 else 0
                                print(f"  [{total_done}/{total_calls}] "
                                      f"{completed} calls ({skipped} skipped), "
                                      f"rate={rate:.1f}/s, ETA={eta_m:.0f}m")

    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED] {completed} calls completed, {skipped} skipped.")
    finally:
        f.close()

    elapsed = time.time() - start_time
    print(f"\nDone. {completed} calls completed, {skipped} skipped in {elapsed/60:.1f}m")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
