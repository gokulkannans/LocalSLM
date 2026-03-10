"""
run_all.py — Full Pipeline Runner
===================================
Runs all 5 modules in sequence and opens the dashboard.

Usage:
    python run_all.py              # full run
    python run_all.py --skip-eval  # skip quality eval (faster)
    python run_all.py --dashboard  # just open dashboard with existing results
"""

import sys
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent


def run(module_path: str, label: str):
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    result = subprocess.run([sys.executable, str(ROOT / module_path)], cwd=ROOT)
    if result.returncode != 0:
        print(f"\n❌ {label} failed. Check output above.")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-eval", action="store_true", help="Skip quality evaluation"
    )
    parser.add_argument(
        "--dashboard", action="store_true", help="Just launch dashboard"
    )
    args = parser.parse_args()

    if not args.dashboard:
        run("profiler.py", "M1 — Hardware Profile")
        run("benchmarker.py", "M2 — Speed Benchmark (~5 min)")

        if not args.skip_eval:
            run("evaluator.py", "M3 — Quality Evaluation (~10 min)")

        run("analyzer.py", "M4 — Tradeoff Analysis")
        run("router.py", "M5 — Constraint Router")

    print(f"\n{'=' * 60}")
    print(f"  🚀 Launching dashboard...")
    print(f"{'=' * 60}\n")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "m6_dashboard/app.py")]
    )
