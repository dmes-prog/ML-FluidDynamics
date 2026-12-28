# Benchmark plots

This page contains plots generated from a seeded **synthetic** benchmark of
all ten registered flow cases. It is a software self-consistency check, not
validation against laboratory or field measurements.

## Experimental setup

- Seed: `20261218`
- Trials per flow case and noise level: `20`
- Measurement points per profile: `32`
- Relative Gaussian noise levels: `0%, 1%, 3%, 5%`
- Total profiles: `800`
- 95% Wilson score intervals are reported for aggregate top-1 and top-3
  proportions.

The candidate set is all ten registered cases: `couette`, `poiseuille_plane`,
`couette_poiseuille`, `hagen_poiseuille`, `stokes_first`, `stokes_second`,
`blasius`, `womersley`, `laplace_dirichlet`, and `power_law`. Every profile is
fitted against, and ranked among, all ten candidates.
The noise standard deviation is a fraction of the peak absolute clean profile
velocity. Each trial draws parameters from the case's declared sampling ranges.
Classification is evaluated against the generating case. RMSE is evaluated
using the fit for the known generating case, independently of the winning
candidate.

## Identification accuracy

![Top-1 accuracy and top-3 recall](benchmark_accuracy.png)

| Relative noise | Top-1 accuracy | Top-3 recall |
|---:|---:|---:|
| 0% | 100.0% | 100.0% |
| 1% | 99.5% | 100.0% |
| 3% | 96.0% | 100.0% |
| 5% | 94.0% | 98.5% |

Across all 800 profiles, top-1 accuracy was **97.38%** (95% Wilson interval:
**96.02–98.28%**) and top-3 recall was **99.63%** (95% Wilson interval:
**98.90–99.87%**). At 5% noise, `couette` and `blasius` are the weakest cases
(80% top-1 each; 20 trials per cell, so large uncertainty). These intervals quantify binomial sampling uncertainty for
this synthetic benchmark only; they do not account for model mismatch or
experimental uncertainty.

## Accuracy by flow case

![Top-1 accuracy heatmap](benchmark_case_heatmap.png)

## Fit error

![RMSE for the known generating model](benchmark_rmse.png)

- Mean true-case RMSE: **0.03164** velocity units.
- Median ranking/fit time: **0.152 s** per profile on the recorded environment.

Runtime is environment-dependent and should not be treated as a portable speed
claim.

## Reproduce

From the repository root, with the plotting extra installed:

```bash
python examples/benchmark_matrix.py --all-cases --output benchmark-results
python -m pip install -e ".[plot]"
python examples/plot_benchmark_results.py
```

The first command writes trial-level results and summaries to a separate
`benchmark-results/` directory. The plotting command re-runs the same
deterministic benchmark (all ten cases) and overwrites the checked-in
`docs/benchmark_*` files; review the differences before committing them.

The run-level raw data are stored in `benchmark_trials.csv`, grouped summaries
(including Wilson intervals) in `benchmark_summary.csv`, and environment
metadata in `benchmark_metadata.json`. The benchmark is deterministic for the
recorded seed and software environment, but optimizer/runtime behaviour may
vary across dependency versions and platforms.
