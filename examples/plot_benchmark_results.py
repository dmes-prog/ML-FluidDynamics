"""Regenerate the benchmark figures stored in docs/.

Run from the repository root:
    python examples/plot_benchmark_results.py

This runs a deterministic synthetic benchmark over all registered cases. It is not experimental validation.
"""
from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path

import scipy

import matplotlib.pyplot as plt
import numpy as np

from benchmark_matrix import run_benchmark, wilson_interval

from mlfluiddynamics.cases import list_cases

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NOISE = [0.0, 0.01, 0.03, 0.05]
TRIALS = 20
POINTS = 32
SEED = 20261218


def main() -> None:
    case_names = tuple(case.name for case in list_cases())
    rows, summaries = run_benchmark(
        trials=TRIALS, noise_levels=NOISE, points=POINTS, seed=SEED,
        case_names=case_names,
    )
    DOCS.mkdir(exist_ok=True)
    with (DOCS / "benchmark_trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (DOCS / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    metadata = {
        "seed": SEED, "trials_per_case_noise": TRIALS, "measurement_points": POINTS,
        "noise_fractions": NOISE, "profiles": len(rows), "python": sys.version,
        "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
        "interpretation": "Synthetic self-consistency benchmark; not experimental validation.",
        "confidence_intervals": "95% Wilson score intervals for top-1 and top-3 proportions.",
        "case_names": list(case_names), "case_count": len(case_names),
        "candidate_set_mode": "all registered cases",
    }
    (DOCS / "benchmark_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cases = list(dict.fromkeys(r["true_case"] for r in rows))
    x = np.arange(len(NOISE))
    by_noise = []
    for noise in NOISE:
        subset = [r for r in rows if r["noise_fraction"] == noise]
        n = len(subset)
        top1_count = sum(r["top1_correct"] for r in subset)
        top3_count = sum(r["top3_correct"] for r in subset)
        top1_low, top1_high = wilson_interval(top1_count, n)
        top3_low, top3_high = wilson_interval(top3_count, n)
        by_noise.append({
            "top1_accuracy": top1_count / n, "top1_ci95_low": top1_low,
            "top1_ci95_high": top1_high, "top3_recall": top3_count / n,
            "top3_ci95_low": top3_low, "top3_ci95_high": top3_high,
        })
    accuracy = [r["top1_accuracy"] for r in by_noise]
    top3 = [r["top3_recall"] for r in by_noise]
    top1_err = [[a - r["top1_ci95_low"] for a, r in zip(accuracy, by_noise)],
                [r["top1_ci95_high"] - a for a, r in zip(accuracy, by_noise)]]
    top3_err = [[a - r["top3_ci95_low"] for a, r in zip(top3, by_noise)],
                [r["top3_ci95_high"] - a for a, r in zip(top3, by_noise)]]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(x, accuracy, yerr=top1_err, marker="o", capsize=4, linewidth=2, label="Top-1 accuracy (95% Wilson CI)")
    ax.errorbar(x, top3, yerr=top3_err, marker="s", capsize=4, linewidth=2, label="Top-3 recall (95% Wilson CI)")
    ax.set(xticks=x, xticklabels=[f"{n:.0%}" for n in NOISE],
           ylim=(-0.04, 1.04), xlabel="Relative Gaussian noise",
           ylabel="Fraction correctly identified",
           title="Synthetic benchmark: identification vs. noise")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS / "benchmark_accuracy.png", dpi=180)
    plt.close(fig)

    matrix = np.array([[np.mean([r["top1_correct"] for r in rows
                                  if r["true_case"] == case and r["noise_fraction"] == n])
                        for n in NOISE] for case in cases])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    image = ax.imshow(matrix, vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=range(len(NOISE)), xticklabels=[f"{n:.0%}" for n in NOISE],
           yticks=range(len(cases)), yticklabels=cases,
           xlabel="Relative Gaussian noise", title="Top-1 accuracy by flow case and noise")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Top-1 accuracy")
    fig.tight_layout()
    fig.savefig(DOCS / "benchmark_case_heatmap.png", dpi=180)
    plt.close(fig)

    means, stds = [], []
    for n in NOISE:
        values = [r["true_case_rmse"] for r in rows if r["noise_fraction"] == n]
        means.append(np.mean(values))
        stds.append(np.std(values, ddof=1))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(x, means, yerr=stds, marker="o", capsize=4, linewidth=2)
    ax.set(xticks=x, xticklabels=[f"{n:.0%}" for n in NOISE],
           xlabel="Relative Gaussian noise", ylabel="RMSE (velocity units)",
           title="Fit error for the known generating model")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(DOCS / "benchmark_rmse.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
