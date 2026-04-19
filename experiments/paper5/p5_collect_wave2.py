"""Paper 5 Wave 2: Data collection with true replicate seeds + interventions.

Calls LLM APIs via the existing benchmark harness to collect data that fixes
three gaps in the wave 1 dataset:
  1. True replicate seeds (multiple calls per model/task/temperature)
  2. Intervention variation (baseline, best-of-N, system prompt)
  3. Draw-level Best-of-N logging

Outputs kit-format CSVs compatible with the Paper 5 experiment pipeline.

Usage:
  # Phase 1: Baseline summarization with 10 seeds (highest priority)
  python p5_collect_wave2.py --intervention baseline --task_type summ --seeds 10 --resume

  # Phase 2: Baseline code with 5 seeds
  python p5_collect_wave2.py --intervention baseline --task_type code --seeds 5 --resume

  # Phase 3: System prompt intervention (4 controllable models)
  python p5_collect_wave2.py --intervention system_prompt --task_type summ --seeds 5 --resume

  # Phase 4: Best-of-N (4 controllable models, 2 temperatures)
  python p5_collect_wave2.py --intervention best_of_n --task_type summ --seeds 3 \\
    --temperatures 0.2,0.8 --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import socket
import numpy as np
import pandas as pd
import requests

# ── Force IPv4 ─────────────────────────────────────────────────────────────
# Some providers (Groq, Mistral, Anthropic) resolve to IPv6 first, but the
# local network drops IPv6 TLS handshakes.  Monkey-patch socket to prefer v4.
_orig_getaddrinfo = socket.getaddrinfo

def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

socket.getaddrinfo = _ipv4_getaddrinfo

# ── Load API keys from the benchmark .env ──────────────────────────────────
# The .env uses PowerShell syntax ($env:VAR = "val"), so we parse manually.
def _load_ps_env(path: str) -> None:
    """Parse PowerShell-style .env and inject into os.environ."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Handle: $env:KEY = "value" or $env:KEY = 'value' or $env:KEY = value
            if line.startswith("$env:") and "=" in line:
                rest = line[5:]  # strip "$env:"
                key, _, val = rest.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                os.environ[key] = val

_ENV_PATH = os.path.join(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3", ".env")
_load_ps_env(_ENV_PATH)

# ── Import the existing benchmark harness ──────────────────────────────────
HARNESS_DIR = Path(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3\scripts")
sys.path.insert(0, str(HARNESS_DIR))

from run_llm_gec_benchmark import (  # noqa: E402
    call_model,
    compute_csk,
    estimate_tokens,
    get_api_key,
    load_providers,
    load_tasks,
    score_usefulness_task_aware,
)

# ── Constants ──────────────────────────────────────────────────────────────

WAVE2_MODELS_ALL = [
    ("cohere", "command-r-08-2024"),           # strongest summ controllability
    ("groq", "llama-3.3-70b-versatile"),       # highest summ R²
    ("openai", "gpt-4.1"),                     # negative slope summ
    ("mistral", "mistral-small-latest"),        # moderate summ controllability
    ("anthropic", "claude-3-haiku-20240307"),   # budget control
    ("anthropic", "claude-sonnet-4-5-20250929"),  # premium control
]

WAVE2_MODELS_CONTROLLABLE = [
    ("cohere", "command-r-08-2024"),
    ("groq", "llama-3.3-70b-versatile"),
    ("openai", "gpt-4.1"),
    ("mistral", "mistral-small-latest"),
]

# Task-type mapping: llm_tasks_v2 uses "summary" and "code"
TASK_TYPE_MAP = {
    "summ": "summary",
    "code": "code",
}

WAVE2_COLUMNS = [
    "policy_id", "task_id", "seed", "Y", "X", "temperature",
    "max_tokens", "best_of_n",
    "task_type", "model_id", "intervention_id",
    "draw_id", "selected",
    "input_tokens", "output_tokens", "latency_s",
    "provider", "model",
    "normalization_strategy",
]

SYSTEM_MSG_CONCISE = "Be concise and precise. Prioritize accuracy over length."


# ── System-message-aware call shims ───────────────────────────────────────

def call_openai_with_system(
    base_url: str, api_key: str, model: str, prompt: str,
    system_msg: str, max_tokens: int = 512, temperature: float = 0.2,
) -> Tuple[str, int, int, float]:
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages = [{"role": "system", "content": system_msg}, {"role": "user", "content": prompt}]
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    t0 = time.time()
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    latency = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    try:
        output_text = data["choices"][0]["message"]["content"]
    except Exception:
        output_text = json.dumps(data)
    return output_text, estimate_tokens(prompt), estimate_tokens(output_text), latency


def call_anthropic_with_system(
    base_url: str, api_key: str, model: str, prompt: str,
    system_msg: str, max_tokens: int = 512, temperature: float = 0.2,
) -> Tuple[str, int, int, float]:
    url = f"{base_url}/v1/messages"
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    payload = {
        "model": model, "max_tokens": max_tokens, "temperature": temperature,
        "system": system_msg,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    }
    t0 = time.time()
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    latency = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    try:
        parts = [c.get("text", "") for c in data.get("content", []) if isinstance(c, dict)]
        output_text = "".join(parts)
    except Exception:
        output_text = json.dumps(data)
    return output_text, estimate_tokens(prompt), estimate_tokens(output_text), latency


def call_cohere_with_system(
    base_url: str, api_key: str, model: str, prompt: str,
    system_msg: str, max_tokens: int = 512, temperature: float = 0.2,
) -> Tuple[str, int, int, float]:
    url = f"{base_url}/chat"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model, "message": prompt,
        "max_tokens": max_tokens, "temperature": temperature,
        "preamble": system_msg,
    }
    t0 = time.time()
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    latency = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    try:
        output_text = data.get("text") or data.get("message", "")
        if not output_text and "output_text" in data:
            output_text = data["output_text"]
    except Exception:
        output_text = json.dumps(data)
    return output_text, estimate_tokens(prompt), estimate_tokens(output_text), latency


def call_google_with_system(
    base_url: str, api_key: str, model: str, prompt: str,
    system_msg: str, max_tokens: int = 512, temperature: float = 0.2,
) -> Tuple[str, int, int, float]:
    url = f"{base_url}/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "systemInstruction": {"parts": [{"text": system_msg}]},
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
    }
    t0 = time.time()
    resp = requests.post(url, json=payload, timeout=120)
    latency = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    try:
        candidates = data.get("candidates", [])
        if candidates and "content" in candidates[0]:
            parts = candidates[0]["content"].get("parts", [])
            output_text = "".join(p.get("text", "") for p in parts)
        else:
            output_text = json.dumps(data)
    except Exception:
        output_text = json.dumps(data)
    return output_text, estimate_tokens(prompt), estimate_tokens(output_text), latency


def call_model_with_system(
    provider: str, provider_cfg: Dict[str, Any], model: str,
    prompt: str, system_msg: str,
    max_tokens: int = 512, temperature: float = 0.2,
) -> Tuple[str, int, int, float]:
    """Dispatch to provider-specific shim with system message support."""
    base_url = provider_cfg["base_url"]
    api_key = get_api_key(provider_cfg["api_key_env"])

    if provider in ("openai", "groq", "xai", "mistral"):
        return call_openai_with_system(base_url, api_key, model, prompt, system_msg, max_tokens, temperature)
    elif provider == "anthropic":
        return call_anthropic_with_system(base_url, api_key, model, prompt, system_msg, max_tokens, temperature)
    elif provider == "cohere":
        return call_cohere_with_system(base_url, api_key, model, prompt, system_msg, max_tokens, temperature)
    elif provider == "google":
        return call_google_with_system(base_url, api_key, model, prompt, system_msg, max_tokens, temperature)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ── Resume helpers ────────────────────────────────────────────────────────

def load_existing_keys(csv_path: str) -> Set[Tuple]:
    """Load already-collected resume keys from an output CSV."""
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


def make_key(provider: str, model: str, task_id: str, temperature: float,
             seed: int, intervention_id: str, draw_id: int) -> Tuple:
    return (provider, model, str(task_id), str(temperature), str(seed),
            intervention_id, str(draw_id))


# ── Single API call ───────────────────────────────────────────────────────

def make_one_call(
    provider: str, provider_cfg: Dict[str, Any], model: str,
    task_row: pd.Series, temperature: float, seed_idx: int,
    draw_id: int, intervention_id: str, system_msg: Optional[str],
    best_of_n: int, max_retries: int = 3, retry_delay: float = 5.0,
) -> Dict[str, Any]:
    """Execute a single LLM API call, return a record dict."""
    prompt = str(task_row["prompt"])
    max_tokens = int(task_row.get("max_tokens", 256))
    task_type = str(task_row.get("task_type", "unknown"))
    task_id = str(task_row["task_id"])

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
        except requests.exceptions.HTTPError as e:
            status = getattr(e.response, "status_code", None) if e.response else None
            if status == 429 and attempt < max_retries - 1:
                wait = retry_delay * (2 ** attempt)
                print(f"  [429] Rate limited, waiting {wait:.0f}s...")
                time.sleep(wait)
                continue
            elif attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            else:
                print(f"  [ERR] {provider}/{model} task={task_id} temp={temperature}: {e}")
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            else:
                print(f"  [ERR] {provider}/{model} task={task_id} temp={temperature}: {e}")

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
        "best_of_n": best_of_n,
        "task_type": task_type,
        "model_id": frontier_id,
        "intervention_id": intervention_id,
        "draw_id": draw_id,
        "selected": False,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
        "latency_s": round(float(latency), 3),
        "provider": provider,
        "model": model,
        "normalization_strategy": "raw",
    }


# ── JSONL sidecar for raw outputs ─────────────────────────────────────────

def log_raw_output(sidecar_path: str, record: Dict[str, Any], output_text: str) -> None:
    """Append raw output text to a JSONL sidecar (for debugging / re-scoring)."""
    entry = {
        "policy_id": record["policy_id"],
        "task_id": record["task_id"],
        "seed": record["seed"],
        "temperature": record["temperature"],
        "intervention_id": record["intervention_id"],
        "draw_id": record["draw_id"],
        "raw_output": output_text,
    }
    with open(sidecar_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ── Main collection logic ─────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper 5 Wave 2 data collection")
    ap.add_argument("--intervention", choices=["baseline", "best_of_n", "system_prompt", "all"],
                     default="baseline")
    ap.add_argument("--task_type", choices=["summ", "code", "both"], default="both")
    ap.add_argument("--models", default=None,
                     help="Comma-separated provider::model pairs. Default: 6 target models for baseline, "
                          "4 controllable models for interventions.")
    ap.add_argument("--seeds", type=int, default=10,
                     help="Replicate seeds per (model, task, temp) combo.")
    ap.add_argument("--temperatures", default="0.2,0.4,0.8,1.0")
    ap.add_argument("--tasks_csv",
                     default=str(Path(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3") / "llm_tasks_v2.csv"))
    ap.add_argument("--providers_yaml",
                     default=str(Path(r"C:\Users\mycal\brooks_holdings_work\compression_physics_v3") / "config" / "providers.yaml"))
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_retries", type=int, default=3)
    ap.add_argument("--retry_delay", type=float, default=5.0)
    ap.add_argument("--rate_limit_delay", type=float, default=0.5,
                     help="Seconds between API calls.")
    ap.add_argument("--dry_run", action="store_true",
                     help="Print call plan without making API calls.")
    return ap.parse_args()


def resolve_models(args: argparse.Namespace) -> List[Tuple[str, str]]:
    """Determine which models to run based on CLI args and intervention type."""
    if args.models:
        pairs = []
        for m in args.models.split(","):
            m = m.strip()
            if "::" in m:
                provider, model = m.split("::", 1)
                pairs.append((provider, model))
        return pairs
    if args.intervention in ("best_of_n", "system_prompt"):
        return WAVE2_MODELS_CONTROLLABLE
    return WAVE2_MODELS_ALL


def build_intervention_configs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Build list of intervention configurations to run."""
    configs = []
    if args.intervention in ("baseline", "all"):
        configs.append({
            "intervention_id": "baseline",
            "system_msg": None,
            "best_of_n": 1,
            "draws_per_seed": 1,
            "seeds": args.seeds,
        })
    if args.intervention in ("system_prompt", "all"):
        configs.append({
            "intervention_id": "system_concise",
            "system_msg": SYSTEM_MSG_CONCISE,
            "best_of_n": 1,
            "draws_per_seed": 1,
            "seeds": min(args.seeds, 5),
        })
    if args.intervention in ("best_of_n", "all"):
        configs.append({
            "intervention_id": "best_of_3",
            "system_msg": None,
            "best_of_n": 3,
            "draws_per_seed": 3,
            "seeds": min(args.seeds, 3),
        })
        configs.append({
            "intervention_id": "best_of_5",
            "system_msg": None,
            "best_of_n": 5,
            "draws_per_seed": 5,
            "seeds": min(args.seeds, 3),
        })
    return configs


def count_planned_calls(
    models: List[Tuple[str, str]], tasks: pd.DataFrame,
    temperatures: List[float], configs: List[Dict[str, Any]],
) -> int:
    total = 0
    for cfg in configs:
        total += len(models) * len(tasks) * len(temperatures) * cfg["seeds"] * cfg["draws_per_seed"]
    return total


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    providers_cfg = load_providers(args.providers_yaml)
    tasks_df = load_tasks(args.tasks_csv)
    temperatures = [float(t) for t in args.temperatures.split(",") if t.strip()]
    models = resolve_models(args)
    configs = build_intervention_configs(args)

    # Filter tasks by type
    if args.task_type == "summ":
        tasks_df = tasks_df[tasks_df["task_type"] == "summary"].reset_index(drop=True)
    elif args.task_type == "code":
        tasks_df = tasks_df[tasks_df["task_type"] == "code"].reset_index(drop=True)
    else:
        tasks_df = tasks_df[tasks_df["task_type"].isin(["summary", "code"])].reset_index(drop=True)

    total_planned = count_planned_calls(models, tasks_df, temperatures, configs)
    print(f"Wave 2 Collection Plan:")
    print(f"  Models:        {len(models)} ({', '.join(f'{p}::{m}' for p, m in models)})")
    print(f"  Tasks:         {len(tasks_df)} ({args.task_type})")
    print(f"  Temperatures:  {temperatures}")
    print(f"  Interventions: {[c['intervention_id'] for c in configs]}")
    print(f"  Total calls:   {total_planned:,}")
    est_hours = total_planned * args.rate_limit_delay / 3600
    print(f"  Est. time:     {est_hours:.1f} hours at {args.rate_limit_delay}s/call")
    print()

    if args.dry_run:
        print("[DRY RUN] No API calls made.")
        return

    # Output CSV path
    out_path = os.path.join(args.out_dir, f"p5_wave2_{args.task_type}_{args.intervention}.csv")
    sidecar_path = os.path.join(args.out_dir, f"p5_wave2_{args.task_type}_{args.intervention}_raw.jsonl")

    # Resume support
    existing_keys: Set[Tuple] = set()
    if args.resume:
        existing_keys = load_existing_keys(out_path)
        print(f"[RESUME] Loaded {len(existing_keys)} existing keys from {out_path}")

    # Open CSV for append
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

            for cfg in configs:
                iid = cfg["intervention_id"]
                n_draws = cfg["draws_per_seed"]
                n_seeds = cfg["seeds"]
                sys_msg = cfg["system_msg"]
                bon = cfg["best_of_n"]

                for _, task_row in tasks_df.iterrows():
                    tid = str(task_row["task_id"])

                    for temp in temperatures:
                        for seed_idx in range(n_seeds):
                            # For BoN: collect all draws, mark selected, write batch
                            if n_draws > 1:
                                # Check if all draws already exist
                                all_exist = all(
                                    make_key(provider, model, tid, temp, seed_idx, iid, d) in existing_keys
                                    for d in range(n_draws)
                                )
                                if all_exist:
                                    skipped += n_draws
                                    continue

                                draw_records = []
                                for draw_id in range(n_draws):
                                    key = make_key(provider, model, tid, temp, seed_idx, iid, draw_id)
                                    if key in existing_keys:
                                        skipped += 1
                                        continue

                                    rec = make_one_call(
                                        provider, pcfg, model, task_row, temp,
                                        seed_idx, draw_id, iid, sys_msg, bon,
                                        max_retries=args.max_retries,
                                        retry_delay=args.retry_delay,
                                    )
                                    draw_records.append(rec)
                                    completed += 1
                                    time.sleep(args.rate_limit_delay)

                                # Mark best draw as selected
                                if draw_records:
                                    effs = [r["Y"] / max(r["X"], 1e-12) for r in draw_records]
                                    best_idx = int(np.argmax(effs))
                                    draw_records[best_idx]["selected"] = True

                                    for rec in draw_records:
                                        writer.writerow(rec)
                                    f.flush()

                            else:
                                # Single-draw (baseline or system_prompt)
                                key = make_key(provider, model, tid, temp, seed_idx, iid, 0)
                                if key in existing_keys:
                                    skipped += 1
                                    continue

                                rec = make_one_call(
                                    provider, pcfg, model, task_row, temp,
                                    seed_idx, 0, iid, sys_msg, bon,
                                    max_retries=args.max_retries,
                                    retry_delay=args.retry_delay,
                                )
                                writer.writerow(rec)
                                f.flush()
                                completed += 1
                                time.sleep(args.rate_limit_delay)

                            # Progress
                            total_done = completed + skipped
                            if completed > 0 and completed % 100 == 0:
                                elapsed = time.time() - start_time
                                rate = completed / elapsed if elapsed > 0 else 0
                                remaining = total_planned - total_done
                                eta_h = remaining / rate / 3600 if rate > 0 else 0
                                print(f"  [{total_done}/{total_planned}] "
                                      f"{completed} calls ({skipped} skipped), "
                                      f"rate={rate:.1f}/s, ETA={eta_h:.1f}h")

    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED] {completed} calls completed, {skipped} skipped.")
    finally:
        f.close()

    elapsed = time.time() - start_time
    print(f"\nDone. {completed} calls completed, {skipped} skipped in {elapsed/60:.1f}m")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
