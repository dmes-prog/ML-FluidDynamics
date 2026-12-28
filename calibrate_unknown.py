"""Calibration report for the adequacy test: classic versus parametric bootstrap.

    python examples/calibrate_unknown.py                  # full run, roughly an hour
    python examples/calibrate_unknown.py --trials 50      # quick look

See :mod:`mlfluiddynamics.statistical_calibration` for the definitions.
"""
from __future__ import annotations

import argparse

import numpy as np

from mlfluiddynamics.statistical_calibration import calibration_report

# linear models only: their fits are fast enough for thousands of bootstrap refits
MODELS = {"poiseuille_plane": (1.0,), "couette_poiseuille": (0.5, 1.0)}


def _bump(height: float):
    return lambda s: 4 * s * (1 - s) + height * np.exp(-((s - 0.7) / 0.08) ** 2)


OUTSIDE = {"Poiseuille + 5 % bump": _bump(0.05), "Poiseuille + 15 % bump": _bump(0.15)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--boot", type=int, default=99)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    report = calibration_report(MODELS, outside=OUTSIDE, trials=args.trials, n_boot=args.boot,
                                seed=args.seed, progress=True)
    print()
    print(report.table())


if __name__ == "__main__":
    main()
