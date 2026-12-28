# Validation status

This document separates tests that are executable in this repository from
claims that still require external evidence.

## Automated checks

Run from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/benchmark.py
python examples/benchmark_starts.py
```

The test suite includes:
- unit tests for the analytical profile definitions and parameter fitting;
- finite-difference gradient checks for the NumPy FlowNet implementation;
- synthetic-data identification tests;
- independent finite-difference reference calculations for selected cases;
- uncertainty-coverage experiments under the stated synthetic noise model;
- regression tests for the physics-constrained quadratic estimator.

## Scope and limitations

Passing these tests does **not** establish validity on experimental data.
Most identification benchmarks generate data from the same model families
that are subsequently fitted. This is useful for regression testing but can
overstate performance under model mismatch.

The current validation does not establish:
- robustness to measurement bias, correlated noise, missing boundary points,
  unknown domain endpoints, or probe-position uncertainty;
- correct model selection when the true profile is absent from the library;
- validity of the empirical power-law model outside its calibration regime;
- uncertainty coverage under heteroscedastic or non-Gaussian measurement noise;
- suitability for safety-critical engineering decisions.

The `mlfluiddynamics.pinn` module provides two distinct backends for steady
one-dimensional constant-forcing shear flows. The default `backend="lstsq"`
is a deterministic quadratic physics-constrained least-squares estimator; it
is not a neural PINN. The optional `backend="torch"` is an experimental
PyTorch PINN trained with a PDE-residual penalty and warm-started from the
least-squares estimate. It is not used by FlowNet and has a separate optional
dependency/CI job. Neither backend solves pipe, transient, turbulent, or
multidimensional flow problems. Passing the torch unit test checks only the
implemented synthetic recovery case; it is not a broad PINN validation.

## Recommended experimental validation protocol

Before using results as engineering evidence:

1. Acquire independently measured profiles with documented geometry, fluid
   properties, temperature, operating point, instrument resolution, and
   calibration uncertainty.
2. Reserve complete experiments or operating conditions as a hold-out set;
   do not randomly split individual points from the same profile.
3. Include repeat measurements and quantify probe-position uncertainty.
4. Compare predicted profiles and derived quantities against reference
   measurements, reporting bias, RMSE, confidence-interval coverage, and
   failure cases.
5. Include at least one profile whose physics is intentionally absent from
   the model library to test whether BIC can signal model inadequacy. BIC
   always ranks the supplied candidates; it does not prove that the winner
   is physically correct.
6. Publish raw data, preprocessing steps, software version, and random seeds
   alongside benchmark results.


## Residual screening (new)

For every reported fit, retain a residual diagnostic report using
`mlfluiddynamics.diagnose`. If instrument noise is known independently, pass it as
`noise_std` in the same velocity units as the measurements. Do not estimate
that value from the same fitted residuals and then interpret standardized
residual thresholds as an independent test. Investigate strong lag-1
correlation, systematic bias, and outliers before interpreting BIC rankings.


## Benchmark matrix (synthetic)

`examples/benchmark_matrix.py` provides a seeded, repeatable matrix over all
registered cases when called with `--all-cases` (the checked-in run). It uses 20
trials per case and noise level (800 profiles total). Without the flag it runs a
fixed eight-case subset, which is not comparable to the checked-in results. It reports identification
accuracy, top-3 recall, true-model residual error, range-normalised parameter
error and runtime. The summary includes 95% Wilson score intervals for the
binomial identification proportions. Raw trial rows, grouped summaries and
Python/NumPy/SciPy/platform metadata are stored under `docs/`. Because generation
and fitting share the same analytical model family, these results are a software
regression benchmark, not independent physical validation.


## Known limits of the diagnostics

- **FlowNet outputs** are softmax values, not calibrated probabilities. With noisy data
  they tend to overstate the hit rate.
- **Suggested measurement positions** keep the fitted parameters fixed. Refitting after new
  measurements usually separates the two models less than predicted.
- **Parameter warnings** come from the linearised covariance. No warning does not prove
  that the parameters are unique.

## Unknown-flow detection (status)

Implemented: `mlfluiddynamics.unknown.detect_unknown` (residual-structure F-test, runs test, optional chi-square test;
a data set is UNKNOWN only if all candidates are rejected and the best has > `tolerance` systematic error).
The repository includes `examples/benchmark_unknown.py` to explore false alarms
on library-generated profiles and detection of seven hand-made out-of-library
profiles. Its results depend on the command-line settings and random seed; no
checked-in result table or raw output of that script supports a fixed
detection-rate claim (for false alarms of two linear models see below). Treat the script as an exploratory synthetic experiment,
not as a calibrated performance guarantee. **Not done:** validation on real
experimental data and a statistical guarantee under correlated noise. The
detector is a screening tool, not proof that a model is physically correct.


### Calibration of the adequacy test

`mlfluiddynamics.statistical_calibration` compares the classic test of `detect_unknown`
with a parametric bootstrap that refits every simulated data set. Settings: level 5 %,
noise 2 % of the peak velocity, 300 trials per cell, 99 bootstrap samples, seed 5.
Percentages with 95 % Wilson intervals. *False alarm*: the correct model is rejected.
*Detection*: a profile outside the fitted model is rejected. `rho` is the AR(1)
correlation between neighbouring points; the bootstrap is **given the true value**.
*Correlation flag*: share of data sets in which `detect_residual_correlation` fires.

| Kind | Data | Fitted model | Points | rho | classic | bootstrap | correlation flag |
|---|---|---|---:|---:|---:|---:|---:|
| false alarm | poiseuille_plane | poiseuille_plane | 15 | 0.0 | 3 % (2-6) | 5 % (3-8) | 5 % (3-8) |
| false alarm | poiseuille_plane | poiseuille_plane | 15 | 0.3 | 12 % (9-17) | 4 % (3-7) | 24 % (19-29) |
| false alarm | poiseuille_plane | poiseuille_plane | 15 | 0.6 | 33 % (28-39) | 4 % (2-6) | 65 % (59-70) |
| false alarm | poiseuille_plane | poiseuille_plane | 40 | 0.0 | 4 % (2-6) | 6 % (4-10) | 6 % (4-10) |
| false alarm | poiseuille_plane | poiseuille_plane | 40 | 0.3 | 26 % (21-31) | 6 % (4-10) | 52 % (46-57) |
| false alarm | poiseuille_plane | poiseuille_plane | 40 | 0.6 | 78 % (73-83) | 5 % (3-8) | 96 % (94-98) |
| false alarm | couette_poiseuille | couette_poiseuille | 15 | 0.0 | 1 % (0-2) | 3 % (2-6) | 3 % (2-6) |
| false alarm | couette_poiseuille | couette_poiseuille | 15 | 0.3 | 6 % (4-9) | 5 % (3-8) | 24 % (19-29) |
| false alarm | couette_poiseuille | couette_poiseuille | 15 | 0.6 | 20 % (16-25) | 2 % (1-5) | 48 % (43-54) |
| false alarm | couette_poiseuille | couette_poiseuille | 40 | 0.0 | 2 % (1-4) | 4 % (3-7) | 3 % (1-5) |
| false alarm | couette_poiseuille | couette_poiseuille | 40 | 0.3 | 19 % (15-24) | 5 % (3-8) | 50 % (44-56) |
| false alarm | couette_poiseuille | couette_poiseuille | 40 | 0.6 | 73 % (67-77) | 5 % (3-8) | 97 % (94-98) |
| detection | Poiseuille + 5 % bump | poiseuille_plane | 15 | 0.0 | 2 % (1-5) | 7 % (5-10) | - |
| detection | Poiseuille + 5 % bump | poiseuille_plane | 40 | 0.0 | 33 % (28-39) | 40 % (35-46) | - |
| detection | Poiseuille + 5 % bump | couette_poiseuille | 15 | 0.0 | 4 % (3-7) | 12 % (9-16) | - |
| detection | Poiseuille + 5 % bump | couette_poiseuille | 40 | 0.0 | 28 % (24-34) | 41 % (36-47) | - |
| detection | Poiseuille + 15 % bump | poiseuille_plane | 15 | 0.0 | 15 % (11-19) | 22 % (18-27) | - |
| detection | Poiseuille + 15 % bump | poiseuille_plane | 40 | 0.0 | 100 % (99-100) | 100 % (99-100) | - |
| detection | Poiseuille + 15 % bump | couette_poiseuille | 15 | 0.0 | 13 % (9-17) | 18 % (14-23) | - |
| detection | Poiseuille + 15 % bump | couette_poiseuille | 40 | 0.0 | 100 % (99-100) | 100 % (99-100) | - |

What this shows:

- With correlated noise the classic test rejects correct models in up to 78 % of the cases.
  With the true `rho` supplied, the bootstrap stays between 2 and 6 %.
- With independent noise the classic test is conservative. The bootstrap detected at least
  as many of the tested bumps.
- The correlation flag is weak for short, weakly correlated data (24 % at 15 points,
  `rho = 0.3`).

Limits: two linear models only, evenly spaced points, Gaussian AR(1) noise, correct `rho`.
Not evaluated:

- **A wrong `rho`.** The command line can compare several values (`--bootstrap --rho 0 0.3 0.6`),
  which shows whether the verdict depends on it, not which value is right.
- **Heteroscedastic noise.** The bootstrap simulates one constant noise level, for example
  not noise proportional to the velocity. Its false-alarm rate in that case is unknown.
- **Uneven spacing.** AR(1) is applied from point to point, whatever their distance.
- **Nonlinear models.**
- **The full verdict.** The table tests one model at a level of 5 %, not the decision over
  all candidates at the default level of 1 %.

`detect_unknown` remains the default. The bootstrap verdict is opt-in:

```python
from mlfluiddynamics import load_csv, rank_cases
from mlfluiddynamics.statistical_calibration import detect_unknown_bootstrap

x, u = load_csv("measurements.csv")
report = detect_unknown_bootstrap(rank_cases(x, u), x, u, rho=0.3)
print(report.message)
```

Reproduce with `python examples/calibrate_unknown.py` (roughly an hour).
