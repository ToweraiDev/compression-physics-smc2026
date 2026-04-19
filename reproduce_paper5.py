#!/usr/bin/env python
"""
Reproducibility Kit: Paper 5 (IEEE SMC 2026)
=============================================

Regenerates all artifacts and figures for:
  "Efficiency Engineering via Regime Steering:
   Domain-Local Frontier Normalization and
   Composable Regime Diagnostics for LLM Systems"

Usage:
    python reproduce_paper5.py              # full regeneration
    python reproduce_paper5.py --verify     # check existing artifacts only
    python reproduce_paper5.py --figures    # regenerate figures only (skip CSVs)

Requires: Python >= 3.10, numpy, pandas, matplotlib, adjustText
Install:  pip install -r requirements.txt
"""
import argparse
import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
EXP_DIR = ROOT / "experiments" / "paper5"
ART_DIR = ROOT / "artifacts" / "paper5"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
MANIFEST = ART_DIR / "MANIFEST.json"
LOG_FILE = ART_DIR / "reproduce.log"


# ── Pipeline steps ────────────────────────────────────────────────────

ANALYSIS_STEPS = [
    {
        "name": "Model-level E computation",
        "script": "p5_model_level_E.py",
        "outputs": [
            "model_level_E/model_level_E_results.csv",
            "model_level_E/S_by_temperature.csv",
        ],
    },
    {
        "name": "Self-similarity & composability",
        "script": "p5_self_similarity.py",
        "outputs": [
            "self_similarity/scale_nesting.csv",
            "self_similarity/parameter_stability.csv",
            "self_similarity/task_difficulty_nesting.csv",
            "self_similarity/cross_model_nesting.csv",
        ],
    },
    {
        "name": "Upward steering analysis",
        "script": "p5_analyze_upward.py",
        "outputs": [
            "upward_steering/upward_steering_results.csv",
        ],
    },
]

FIGURE_STEPS = [
    {
        "name": "Figure 1: Phase space map",
        "script": "p5_fig_phase_space.py",
        "outputs": ["figures/fig_phase_space.pdf", "figures/fig_phase_space.png"],
    },
    {
        "name": "Figure 2: Metallic scatter",
        "script": "p5_fig_metallic_scatter.py",
        "outputs": [
            "figures/fig_metallic_scatter.pdf",
            "figures/fig_metallic_scatter.png",
        ],
    },
    {
        "name": "Figure 3: Code steering",
        "script": "p5_fig_code_steering.py",
        "outputs": [
            "figures/fig_code_steering.pdf",
            "figures/fig_code_steering.png",
        ],
    },
    {
        "name": "Figure 4: Upward steering",
        "script": "p5_fig_upward_steering.py",
        "outputs": [
            "figures/fig_upward_steering.pdf",
            "figures/fig_upward_steering.png",
        ],
    },
    {
        "name": "Figure 5: Composability",
        "script": "p5_fig_composability.py",
        "outputs": [
            "figures/fig_composability.pdf",
            "figures/fig_composability.png",
        ],
    },
]


# ── Helpers ───────────────────────────────────────────────────────────


def log(msg, file=None):
    """Print and optionally log to file."""
    print(msg)
    if file:
        file.write(msg + "\n")
        file.flush()


def check_prereqs(require_runtime_packages=True):
    """Verify Python version and optionally required packages."""
    if sys.version_info < (3, 10):
        sys.exit(f"ERROR: Python >= 3.10 required (found {sys.version})")

    if not require_runtime_packages:
        return

    missing = []
    for pkg in ["numpy", "pandas", "matplotlib"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    # adjustText is optional but needed for fig_phase_space
    try:
        __import__("adjustText")
    except ImportError:
        missing.append("adjustText")

    if missing:
        sys.exit(
            f"ERROR: Missing packages: {', '.join(missing)}\n"
            f"  Run: pip install -r requirements.txt"
        )


def check_input_data():
    """Verify all required input CSVs exist."""
    manifest = json.loads(MANIFEST.read_text())
    missing = []
    for entry in manifest["input_data"]:
        path = ROOT / entry["path"]
        if not path.exists():
            missing.append(entry["path"])
        else:
            with open(path) as f:
                reader = csv.reader(f)
                next(reader)  # header
                n = sum(1 for _ in reader)
            if n != entry["rows"]:
                print(
                    f"  WARNING: {entry['path']} has {n} rows "
                    f"(expected {entry['rows']})"
                )
    if missing:
        sys.exit(
            f"ERROR: Missing input data files:\n"
            + "\n".join(f"  {m}" for m in missing)
        )


def run_step(step, logf):
    """Run a single pipeline step, return (success, elapsed_seconds)."""
    script = EXP_DIR / step["script"]
    log(f"\n{'='*60}", logf)
    log(f"  STEP: {step['name']}", logf)
    log(f"  Script: {script.name}", logf)
    log(f"{'='*60}", logf)

    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=600,
    )
    elapsed = time.time() - t0

    if result.stdout:
        logf.write(result.stdout)
    if result.stderr:
        logf.write(result.stderr)

    if result.returncode != 0:
        log(f"  FAILED (exit code {result.returncode}, {elapsed:.1f}s)", logf)
        log(f"  stderr: {result.stderr[:500]}", logf)
        return False, elapsed

    # Check outputs exist
    all_ok = True
    for out in step["outputs"]:
        path = ART_DIR / out
        if path.exists():
            size = path.stat().st_size
            log(f"  OK: {out} ({size // 1024} KB)", logf)
        else:
            log(f"  MISSING: {out}", logf)
            all_ok = False

    log(f"  {'PASS' if all_ok else 'FAIL'} ({elapsed:.1f}s)", logf)
    return all_ok, elapsed


def verify_artifacts(logf):
    """Check all expected artifacts exist with correct row counts."""
    manifest = json.loads(MANIFEST.read_text())
    all_ok = True

    log("\n" + "=" * 60, logf)
    log("  VERIFICATION: CSV artifacts", logf)
    log("=" * 60, logf)

    for entry in manifest["artifacts"]:
        path = ART_DIR / entry["path"]
        if not path.exists():
            log(f"  FAIL: {entry['path']} -- MISSING", logf)
            all_ok = False
            continue

        with open(path) as f:
            reader = csv.reader(f)
            header = next(reader)
            n = sum(1 for _ in reader)

        row_ok = n == entry["rows"]
        col_ok = len(header) == entry["columns"]
        status = "PASS" if (row_ok and col_ok) else "FAIL"
        log(
            f"  {status}: {entry['path']} "
            f"(rows={n}/{entry['rows']}, cols={len(header)}/{entry['columns']})",
            logf,
        )
        if not (row_ok and col_ok):
            all_ok = False

    log("\n" + "=" * 60, logf)
    log("  VERIFICATION: Figures", logf)
    log("=" * 60, logf)

    for entry in manifest["figures"]:
        path = ART_DIR / entry["path"]
        if path.exists():
            size = path.stat().st_size
            log(f"  PASS: {entry['path']} ({size // 1024} KB)", logf)
        else:
            log(f"  FAIL: {entry['path']} -- MISSING", logf)
            all_ok = False

    return all_ok


def copy_figures_to_paper(logf):
    """Copy figure PDFs from artifacts to paper/figures/."""
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    for entry in manifest["figures"]:
        src = ART_DIR / entry["path"]
        dst = PAPER_FIG_DIR / pathlib.Path(entry["path"]).name
        if src.exists():
            shutil.copy2(src, dst)
            log(f"  Copied: {dst.name}", logf)


def spot_check_paper_numbers(logf):
    """Spot-check key paper numbers against artifact data."""
    log("\n" + "=" * 60, logf)
    log("  SPOT CHECK: Paper numbers vs data", logf)
    log("=" * 60, logf)

    # Load model-level E
    mle_path = ART_DIR / "model_level_E" / "model_level_E_results.csv"
    if not mle_path.exists():
        log("  SKIP: model_level_E_results.csv not found", logf)
        return True

    rows = []
    with open(mle_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    checks = []

    # Llama code baseline
    llama = [
        r
        for r in rows
        if "llama" in r["model_id"] and r["intervention_id"] == "baseline" and r["domain"] == "code"
    ]
    if llama:
        r = llama[0]
        checks.append(("Llama code S=0.874", abs(float(r["S_mean"]) - 0.874) < 0.001))
        checks.append(("Llama code E=+0.71", abs(float(r["E_mean"]) - 0.708) < 0.01))

    # Llama system_concise
    llama_sc = [
        r
        for r in rows
        if "llama" in r["model_id"] and r["intervention_id"] == "system_concise" and r["domain"] == "code"
    ]
    if llama_sc:
        r = llama_sc[0]
        checks.append(("Llama concise E=+1.27", abs(float(r["E_mean"]) - 1.272) < 0.01))
        checks.append(("Llama concise S=0.809", abs(float(r["S_mean"]) - 0.809) < 0.001))

    # Bootstrap parameters
    ps_path = ART_DIR / "self_similarity" / "parameter_stability.csv"
    if ps_path.exists():
        with open(ps_path) as f:
            ps = list(csv.DictReader(f))
        if ps:
            r = ps[0]
            checks.append(("Bootstrap k=14.9", abs(float(r["k_mean"]) - 14.9) < 0.1))
            checks.append(("Bootstrap t*=9.26", abs(float(r["t_star_mean"]) - 9.26) < 0.05))

    # Upward steering range
    us_path = ART_DIR / "upward_steering" / "upward_steering_results.csv"
    if us_path.exists():
        us_rows = []
        with open(us_path) as f:
            for r in csv.DictReader(f):
                us_rows.append(r)
        baselines = {
            r["model_id"]: float(r["S_mean"])
            for r in us_rows
            if r["intervention_id"] == "baseline"
        }
        delta_s = []
        for r in us_rows:
            if r["intervention_id"] != "baseline" and r["model_id"] in baselines:
                delta_s.append(float(r["S_mean"]) - baselines[r["model_id"]])
        if delta_s:
            checks.append(("Min dS=-0.37", abs(min(delta_s) - (-0.370)) < 0.005))
            checks.append(("Max dS=-0.03", abs(max(delta_s) - (-0.030)) < 0.005))

    all_ok = True
    for label, passed in checks:
        status = "PASS" if passed else "FAIL"
        log(f"  {status}: {label}", logf)
        if not passed:
            all_ok = False

    return all_ok


# ── Main ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all Paper 5 artifacts and figures."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing artifacts (skip regeneration)",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Regenerate figures only (skip CSV analysis)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  REPRODUCIBILITY KIT: Paper 5 (IEEE SMC 2026)")
    print("=" * 60)

    check_prereqs(require_runtime_packages=not args.verify)
    check_input_data()
    print("  Prerequisites OK")
    print(f"  Root: {ROOT}")

    ART_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(LOG_FILE, "w")

    total_t0 = time.time()
    all_passed = True

    if not args.verify:
        # Run analysis steps (unless --figures)
        if not args.figures:
            for step in ANALYSIS_STEPS:
                ok, _ = run_step(step, logf)
                if not ok:
                    all_passed = False

        # Run figure steps
        for step in FIGURE_STEPS:
            ok, _ = run_step(step, logf)
            if not ok:
                all_passed = False

        # Copy to paper/
        log("\n  Copying figures to paper/figures/...", logf)
        copy_figures_to_paper(logf)

    # Verify
    if not verify_artifacts(logf):
        all_passed = False

    # Spot check
    if not spot_check_paper_numbers(logf):
        all_passed = False

    total_elapsed = time.time() - total_t0

    log(f"\n{'='*60}", logf)
    log(f"  RESULT: {'ALL PASSED' if all_passed else 'SOME FAILURES'}", logf)
    log(f"  Total time: {total_elapsed:.1f}s", logf)
    log(f"  Log: {LOG_FILE}", logf)
    log(f"{'='*60}", logf)

    logf.close()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
