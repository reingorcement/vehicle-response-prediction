"""Evaluate a policy/baseline, or compare two finished runs with matched scenarios."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stability_control.runner import atomic_json, main
from stability_control.reporting import compare_runs

if __name__ == "__main__":
    if "--compare-runs" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--compare-runs", nargs=2, type=Path, required=True, metavar=("FIRST", "SECOND"))
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        atomic_json(args.output, compare_runs(*args.compare_runs))
        print(args.output.resolve())
    else:
        main(default_mode="evaluate", allowed_modes=("evaluate", "baseline", "check"))
