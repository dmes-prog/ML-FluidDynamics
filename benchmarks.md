# Benchmarks and performance

This document separates benchmark generations and explains what their results
do—and do not—show. The figures and CSV files in `docs/` belong to the checked-in
800-profile benchmark matrix.

## 1. Checked-in benchmark matrix: ten cases

The reproducible matrix documented in [BENCHMARK_PLOTS.md](BENCHMARK_PLOTS.md)
contains 800 synthetic profiles:

- ten model classes (all registered cases);
- 20 trials per class and noise level;
- 32 measurement points per profile;
- relative Gaussian noise levels of 0%, 1%, 3%, and 5%;
- fixed seed `20261218`.

The recorded aggregate results are:

| Metric | Result |
|---|---:|
| Top-1 accuracy | 97.38% |
| 95% Wilson interval | 96.02–98.28% |
| Top-3 recall | 99.63% |
| 95% Wilson interval | 98.90–99.87% |
| Median fit / ranking time | 152 ms |

The exact per-noise results, plots, environment, and reproduction instructions
are in [BENCHMARK_PLOTS.md](BENCHMARK_PLOTS.md). This is a synthetic
self-consistency benchmark: profiles are generated from registered analytical
families and then evaluated against that library. It is not a real-measurement
accuracy claim.

## 2. Other exploratory experiments

Earlier project notes contain results from separate ten-case FlowNet
experiments and runtime comparisons. The corresponding raw predictions,
per-profile records, and complete environment metadata are not included in
this repository. Those figures are therefore not presented as release
benchmarks and should not be used as evidence of generalisation or speed.

The checked-in matrix covers all ten registered cases. Earlier results that used
a fixed eight-case set (before Blasius and Womersley were included) are
superseded and must not be compared with these numbers. Reproduce the matrix
with:

```bash
python examples/benchmark_matrix.py --all-cases
```

## 3. How to reproduce the checked-in plots

From the repository root:

```bash
python -m pip install -e ".[plot]"
python examples/plot_benchmark_results.py
```

The checked-in files are:

- `benchmark_trials.csv`: trial-level records;
- `benchmark_summary.csv`: grouped metrics;
- `benchmark_metadata.json`: seed, environment, and interpretation;
- `benchmark_accuracy.png`, `benchmark_case_heatmap.png`, `benchmark_rmse.png`:
  generated figures.

## 4. Interpretation

A high synthetic identification score demonstrates that the implementation can
recover generating models under the benchmark's assumptions. It does not show
that the model library covers real experiments, that measurement errors are
independent Gaussian noise, or that the winning model is physically true.

For a portfolio project, these benchmarks are useful evidence of reproducible
engineering work. Any external-facing claim should name the benchmark, model
count, noise conditions, and synthetic nature of the data.
