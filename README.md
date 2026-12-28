# ML-FluidDynamics

**Which flow model produced this velocity profile?** A Python tool that identifies
one-dimensional velocity profiles by combining analytical solutions, nonlinear fitting,
model selection (BIC) and a small neural network.

<p align="center">
  <img src="docs/demo.png" alt="Example profile identification" width="760">
</p>

<p align="center">
  <a href="docs/BENCHMARK_PLOTS.md">Benchmark</a> ·
  <a href="docs/models.md">Models</a> ·
  <a href="docs/solver.md">Solver</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="VALIDATION.md">Validation and limits</a>
</p>

> Research and portfolio project. Training data and benchmarks are synthetic; the method
> has not been validated against experimental measurements.

## Highlights

- **Own PDE solver:** finite volumes with a documented convergence study.
- **10 flow cases:** Couette, plane Poiseuille, Couette–Poiseuille, Hagen–Poiseuille,
  Stokes' first and second problems, Blasius, Womersley, Laplace–Dirichlet, power law.
- **Physics first:** every candidate is fitted by bounded least squares and ranked by BIC.
- **FlowNet:** a compact NumPy network that shortlists candidates and supplies start values.
- **Honest answers:** reports ambiguous results and profiles that no model describes.
- **Engineering output:** flow rate, wall shear, pressure gradient and Reynolds number
  with uncertainties, where they are defined.

## Quick start

Python 3.10 or newer. In the cloned repository:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"

mlfluiddynamics examples/synthetic_turbulent_duct.csv --nn
```

```python
from mlfluiddynamics import load_csv, rank_cases

x, u = load_csv("examples/synthetic_turbulent_duct.csv")
best = rank_cases(x, u)[0]
print(best.case.name, best.params)
```

If the outermost measurements do not sit at the ends of the flow domain (for example the
walls), state the domain. Otherwise the model and the derived quantities can be wrong:

```bash
mlfluiddynamics measurements.csv --domain 0.0 0.02 --evaluate --viscosity 1.0e-3
```

For data from the wall to the symmetry plane of a channel, add `--geometry half_channel`
(Couette–Poiseuille and power-law fits).

`mlfluiddynamics --list-cases` shows all models. A browser demo that needs no
installation is in [`docs/demo.html`](docs/demo.html) (download and open it).

## How it works

<p align="center">
  <img src="docs/architecture.png" alt="Architecture" width="760">
</p>

The network never decides alone: its candidates are refitted with the model equations,
and BIC accounts for the number of parameters.

## Measurement noise and the adequacy test

The classic test for "none of the models fits" assumes independent noise. With correlated
noise it can reject correct models very often. A parametric bootstrap, which refits every
simulated data set, avoids this **if the correlation `rho` between neighbouring points is
known**:

```bash
mlfluiddynamics measurements.csv --bootstrap --rho 0.3
mlfluiddynamics measurements.csv --bootstrap            # compares rho = 0, 0.3 and 0.6
```

`rho` is not estimated from the data, because a wrong flow model also produces correlated
residuals. The bootstrap is much slower than the classic test (about 45 s for the 25-point example with
three values of `rho`). False-alarm and detection
rates, and the limits of this evaluation, are in [VALIDATION.md](VALIDATION.md).

## Numerical solver

A finite-volume solver for the start-up of a channel flow, verified against the analytical
series solution: second order in space, and first (implicit Euler) or second order
(Crank–Nicolson) in time. Details in [docs/solver.md](docs/solver.md).

<p align="center">
  <img src="docs/solver_convergence.png" alt="Solver convergence in space and time" width="100%">
</p>

## Results

800 synthetic profiles, ten classes, noise levels of 0, 1, 3 and 5 % (BIC fit without FlowNet):

| Metric | Result |
|---|---:|
| Top-1 accuracy | 97.38 % (95 % CI 96.02–98.28 %) |
| Top-3 recall | 99.63 % |
| Top-1 accuracy at 5 % noise | 94.0 % |

The profiles come from the same model families that are fitted, so these numbers show
that the implementation is consistent, not how it performs on real measurements. Selected
implementations are also checked against independent numerical reference solutions.

<p align="center">
  <img src="docs/benchmark_accuracy.png" alt="Benchmark accuracy" width="48%">
  <img src="docs/benchmark_case_heatmap.png" alt="Accuracy by case" width="48%">
</p>

## Limitations

- One-dimensional profiles only, no 2D or 3D fields.
- BIC picks the best of the supplied models; it does not prove that the model is correct.
- Similar profiles can be indistinguishable for noisy or sparse data.
- The unknown-flow detector is a screening tool, calibrated on synthetic data only.
- The browser demo and the FlowNet Python API expect measurements at both domain ends.

## Project layout

```text
src/mlfluiddynamics/   package (solver, models, fitting, FlowNet, diagnostics)
tests/                 unit, regression and numerical-validation tests
examples/              demo, training and benchmark scripts
docs/                  browser demo, plots and technical notes
```

Run the tests with `python -m pytest -q` (takes a few minutes).

## References

- Blasius, H. (1908). Grenzschichten in Flüssigkeiten mit kleiner Reibung.
  *Zeitschrift für Mathematik und Physik*, 56, 1–37.
  [English translation, NACA TM 1256](https://ntrs.nasa.gov/citations/20050028493)
- Womersley, J. R. (1955). Method for the calculation of velocity, rate of flow and viscous
  drag in arteries when the pressure gradient is known. *The Journal of Physiology*, 127,
  553–563. [doi:10.1113/jphysiol.1955.sp005276](https://doi.org/10.1113/jphysiol.1955.sp005276)
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6,
  461–464. [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)
- Raissi, M., Perdikaris, P. & Karniadakis, G. E. (2019). Physics-informed neural networks.
  *Journal of Computational Physics*, 378, 686–707.
  [doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)

## License

[The Unlicense](LICENSE) (public domain), without warranty. Dependencies keep their own licences.
