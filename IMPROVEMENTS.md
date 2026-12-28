# Engineering notes

## Physics-constrained fitting and optional PINN backend

`mlfluiddynamics.pinn.fit_pinn` exposes two explicitly differentiated backends:

- `backend="lstsq"` (default): deterministic least-squares fit of the exact
  quadratic solution family `u_hat(xi) = c0 + c1*xi - 0.5*G_hat*xi**2`.
  This is physics-constrained parameter estimation, not a neural PINN.
- `backend="torch"`: optional experimental PyTorch PINN using a PDE-residual
  penalty. Its forcing term is initialized from the least-squares estimate.
  It is retained as an exploratory comparison and is not used by FlowNet.

Both backends are restricted to steady, one-dimensional, constant-forcing
profiles (plane Couette / plane Poiseuille and their combination). They do not
cover pipe, transient, turbulent, or multidimensional flows. The optional
backend is tested in a separate CI job; a passing synthetic unit test does not
establish general PINN accuracy or experimental validity.

## Benchmark interpretation

The checked-in benchmark matrix is a reproducible synthetic self-consistency
experiment. Every profile is generated from one of the registered analytical
families and then ranked against that same candidate library. It is useful for
regression testing and controlled comparisons, but it does not estimate
performance on real measurements or under substantial model mismatch.

See `docs/BENCHMARK_PLOTS.md` for the exact run configuration and results.
