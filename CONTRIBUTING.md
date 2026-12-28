# Contributing

Thanks for taking an interest in ML-FluidDynamics.

## Development setup

Fork the repository on GitHub, clone your fork using the URL shown by GitHub,
and open a terminal in the repository directory. Then run:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
```

## Before opening a pull request

```bash
python -m pytest -q
```

For changes affecting numerical models, also add or update tests that cover:
- limiting cases and boundary conditions;
- parameter bounds and invalid inputs;
- numerical agreement with an independent reference where practical;
- behaviour under noisy or sparse synthetic observations.

For changes affecting benchmarks, record the random seed, model set, noise
model, number of trials, environment, and exact command used. Keep synthetic
benchmarks clearly distinguished from experimental validation.

## Code and documentation

- Keep public API names and units explicit.
- Document assumptions and limitations, not only successful examples.
- Avoid adding heavy mandatory dependencies when an optional dependency works.
- Do not report synthetic results as experimental performance.
- Keep generated files and benchmark outputs reproducible.

Please describe the motivation, implementation, tests, and any known limitations
in your pull request.
