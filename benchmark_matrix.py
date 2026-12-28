"""Reproducible synthetic benchmark for a defined set of flow cases.

Run from the repository root:
    python examples/benchmark_matrix.py --output benchmark-results

By default, the script uses the fixed eight-case set that produced the
checked-in CSV files. Pass ``--all-cases`` to include every currently
registered analytical profile. This is a software self-consistency benchmark,
not evidence of performance on experimental measurements.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from mlfluiddynamics.cases import get_case, list_cases
from mlfluiddynamics.fitting import rank_cases


# The checked-in CSV files were generated with this eight-case candidate set.
# Keep it explicit so adding a new model does not silently change the benchmark.
CHECKED_IN_MATRIX_CASES = (
    "couette",
    "poiseuille_plane",
    "couette_poiseuille",
    "hagen_poiseuille",
    "stokes_first",
    "stokes_second",
    "laplace_dirichlet",
    "power_law",
)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_benchmark(*, trials: int, noise_levels: list[float], points: int,
                  seed: int, case_names: tuple[str, ...] | list[str] = CHECKED_IN_MATRIX_CASES
                  ) -> tuple[list[dict], list[dict]]:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if points < 5:
        raise ValueError("points must be >= 5")
    if any((not np.isfinite(v) or v < 0) for v in noise_levels):
        raise ValueError("noise levels must be finite and non-negative")

    if not case_names:
        raise ValueError("at least one case must be selected")
    if len(set(case_names)) != len(case_names):
        raise ValueError("case names must be unique")
    cases = [get_case(name) for name in case_names]
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    summaries: list[dict] = []
    started = time.perf_counter()

    for noise in noise_levels:
        for case in cases:
            correct = 0
            top3 = 0
            rmses: list[float] = []
            param_errors: list[float] = []
            durations: list[float] = []
            for trial in range(trials):
                # Include both domain boundaries, with randomized interior probes.
                x = np.sort(np.r_[0.0, rng.uniform(0.0, 1.0, points - 2), 1.0])
                params = case.sample_params(rng)
                clean = np.asarray(case.evaluate(x, params), dtype=float)
                peak = float(np.max(np.abs(clean)))
                sigma = noise * peak
                observed = clean + rng.normal(0.0, sigma, size=clean.shape)

                t0 = time.perf_counter()
                ranking = rank_cases(x, observed, cases=cases)
                elapsed = time.perf_counter() - t0
                predicted = ranking[0].case.name
                names = [item.case.name for item in ranking]
                is_correct = predicted == case.name
                correct += int(is_correct)
                top3 += int(case.name in names[:3])
                durations.append(elapsed)

                # Evaluate the true-case fit independently of the winning model.
                true_fit = next((r for r in ranking if r.case.name == case.name), None)
                if true_fit is not None:
                    rmses.append(true_fit.rmse)
                    fitted = true_fit.normalized_params
                    # Dimensionless error relative to each parameter's declared
                    # sampling interval; avoids mixing amplitudes and shape units.
                    spans = np.maximum(
                        np.asarray(case.sample_ranges)[:, 1]
                        - np.asarray(case.sample_ranges)[:, 0], 1e-12
                    )
                    param_errors.append(float(np.mean(
                        np.abs((np.asarray(fitted) - np.asarray(params)) / spans)
                    )))

                rows.append({
                    "seed": seed, "noise_fraction": noise, "true_case": case.name,
                    "trial": trial, "predicted_case": predicted,
                    "top1_correct": int(is_correct),
                    "top3_correct": int(case.name in names[:3]),
                    "true_case_rmse": true_fit.rmse if true_fit else float("nan"),
                    "normalized_parameter_mae": param_errors[-1] if true_fit else float("nan"),
                    "fit_seconds": elapsed,
                    "n_points": points,
                })

            denom = trials
            top1_low, top1_high = wilson_interval(correct, denom)
            top3_low, top3_high = wilson_interval(top3, denom)
            summaries.append({
                "noise_fraction": noise,
                "true_case": case.name,
                "trials": trials,
                "top1_accuracy": correct / denom,
                "top1_ci95_low": top1_low,
                "top1_ci95_high": top1_high,
                "top3_recall": top3 / denom,
                "top3_ci95_low": top3_low,
                "top3_ci95_high": top3_high,
                "mean_true_case_rmse": float(np.mean(rmses)) if rmses else float("nan"),
                "mean_normalized_parameter_mae": float(np.mean(param_errors)) if param_errors else float("nan"),
                "median_fit_seconds": float(np.median(durations)),
                "total_seconds": float("nan"),
            })

    total = time.perf_counter() - started
    overall_top1 = int(sum(r["top1_correct"] for r in rows))
    overall_top3 = int(sum(r["top3_correct"] for r in rows))
    top1_low, top1_high = wilson_interval(overall_top1, len(rows))
    top3_low, top3_high = wilson_interval(overall_top3, len(rows))
    summaries.append({
        "noise_fraction": "ALL", "true_case": "ALL", "trials": len(rows),
        "top1_accuracy": overall_top1 / len(rows),
        "top1_ci95_low": top1_low, "top1_ci95_high": top1_high,
        "top3_recall": overall_top3 / len(rows),
        "top3_ci95_low": top3_low, "top3_ci95_high": top3_high,
        "mean_true_case_rmse": float(np.nanmean([r["true_case_rmse"] for r in rows])),
        "mean_normalized_parameter_mae": float(np.nanmean([r["normalized_parameter_mae"] for r in rows])),
        "median_fit_seconds": float(np.median([r["fit_seconds"] for r in rows])),
        "total_seconds": total,
    })
    return rows, summaries


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20, help="trials per case and noise level")
    parser.add_argument("--points", type=int, default=32, help="measurement points per profile")
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.05],
                        help="relative Gaussian noise fractions (e.g. 0 .01 .03 .05)")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument(
        "--all-cases", action="store_true",
        help="include every currently registered case instead of the fixed checked-in eight-case set",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args()

    selected_cases = (
        tuple(case.name for case in list_cases())
        if args.all_cases else CHECKED_IN_MATRIX_CASES
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows, summaries = run_benchmark(
        trials=args.trials, noise_levels=args.noise, points=args.points,
        seed=args.seed, case_names=selected_cases
    )
    _write_csv(args.output / "trials.csv", rows)
    _write_csv(args.output / "summary.csv", summaries)
    metadata = {
        "seed": args.seed, "trials_per_case_noise": args.trials,
        "points": args.points, "noise_fractions": args.noise,
        "case_names": list(selected_cases), "case_count": len(selected_cases),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "interpretation": "Synthetic self-consistency benchmark; not experimental validation.",
        "candidate_set_mode": "all registered cases" if args.all_cases else "fixed checked-in eight-case set",
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    overall = summaries[-1]
    print(f"Profiles: {len(rows)} | top-1: {overall['top1_accuracy']:.1%} "
          f"| top-3: {overall['top3_recall']:.1%}")
    print(f"Results written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
