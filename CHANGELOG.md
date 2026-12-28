# Changelog

Notable project changes are recorded here.

## Unreleased

- Added an opt-in bootstrap verdict (`detect_unknown_bootstrap`, `rho_sensitivity`, `--bootstrap`, `--rho`, `--n-boot`).
- Added `statistical_calibration` (residual-correlation check, parametric bootstrap, calibration report) and stated the independence assumption in the command-line output.
- `evaluate` rejects geometries that do not fit the flow case (breaking change).
- Added the `half_channel` geometry with the flow rate and hydraulic diameter of the full channel.
- Added warnings for poorly identifiable parameters.
- Labelled measurement suggestions and FlowNet values as heuristic / uncalibrated.
- No Reynolds number for Blasius boundary layers.
- Added a finite-volume solver for channel start-up flow with a convergence study (`docs/solver.md`).
- Added an optional flow domain (`domain=` / `--domain`) for measurements that do not reach the walls.
- Fixed derived quantities for Womersley flow: pipe geometry (mean velocity, flow rate) and wall shear.
- Added a references section for models, methods and libraries.
- Reworked the repository landing page for portfolio presentation.
- Added focused documentation for the model catalogue, architecture, and
  benchmark interpretation.
- Benchmark script keeps an explicit eight-case subset as its default; `--all-cases` selects every registered model (used for the checked-in run).
- Regenerated the checked-in benchmark matrix over all ten registered cases (800 profiles; top-1 97.38 %, top-3 99.63 %); the eight-case figures are superseded.
- Documented the FlowNet training (data, architecture, seeds, metrics, checksum) in `docs/flownet_training.md`; `examples/train_flownet.py` now writes `docs/flownet_training.json`.
- Added a static GitHub Pages landing page and clarified benchmark limitations.
- Added contribution documentation; released under The Unlicense (public domain).
- Clarified project status and the distinction between numerical verification
  and experimental validation.

## 0.1.0

- Initial packaged project with analytical flow cases, numerical fitting,
  FlowNet, diagnostics, unknown-flow screening, examples, and tests.
