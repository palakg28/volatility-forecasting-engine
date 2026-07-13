"""
run_all.py — reproduce the ENTIRE project end to end with one command.

    ./.venv/bin/python run_all.py

Runs, in order:
    1. Phase 1  — download SPY, compute log returns & realized vol, plots       (notebooks/01_phase1_data.py)
    2. Phase 2  — GARCH/GJR/EGARCH walk-forward forecasts                        (notebooks/02_phase2_garch.py)
    3. Phase 3  — train the LSTM                                                 (notebooks/03_phase3_lstm.py)
    3b. Phase 3 — train the Transformer                                          (notebooks/03b_phase3_transformer.py)
    4. Phase 4  — honest head-to-head evaluation + scoreboard                    (notebooks/04_phase4_evaluate.py)

Each step writes its outputs to data/ and results/. Re-running is safe (files overwrite).
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Phase 1  — data & concept", "notebooks/01_phase1_data.py"),
    ("Phase 2  — GARCH family", "notebooks/02_phase2_garch.py"),
    ("Phase 3  — LSTM", "notebooks/03_phase3_lstm.py"),
    ("Phase 3b — Transformer", "notebooks/03b_phase3_transformer.py"),
    ("Phase 4  — evaluation", "notebooks/04_phase4_evaluate.py"),
]


def main() -> None:
    for title, script in STEPS:
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        result = subprocess.run([sys.executable, str(PROJECT_ROOT / script)], cwd=PROJECT_ROOT)
        if result.returncode != 0:
            print(f"\n!! Step failed: {script} (exit {result.returncode}). Stopping.")
            sys.exit(result.returncode)
    print(f"\n{'=' * 70}\nDONE — see results/04_scoreboard.csv for the final verdict.\n{'=' * 70}")


if __name__ == "__main__":
    main()
