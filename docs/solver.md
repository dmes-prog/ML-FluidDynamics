# Channel start-up solver

`mlfluiddynamics.solver` solves a time-dependent PDE numerically: a fluid at rest between
two walls is set in motion by a constant pressure gradient.

$$\frac{\partial u}{\partial t} = \nu \frac{\partial^2 u}{\partial y^2} + f,\qquad u(0,t)=u(h,t)=0,\qquad u(y,0)=0$$

## Method

- **Space:** cell-centred finite volumes on a uniform grid. The wall flux uses the
  half-cell distance to the wall.
- **Time:** theta scheme (explicit Euler, Crank–Nicolson or implicit Euler), solved with a
  tridiagonal solver. Unstable explicit steps are rejected.

## Reference solution

$$u(y,t) = \frac{f\,y(h-y)}{2\nu} - \sum_{n\ \mathrm{odd}} \frac{4 f h^2}{\nu \pi^3 n^3}\,
\sin\frac{n\pi y}{h}\; e^{-\nu n^2\pi^2 t/h^2}$$

## Convergence

![Convergence of the solver](solver_convergence.png)

Test case: $\nu = h = 1$, $f = 8$, evaluated at $t = 0.1$.

| Cells | RMS error | Observed order |
|---:|---:|---:|
| 8 | 8.49e-3 | – |
| 16 | 2.16e-3 | 1.98 |
| 32 | 5.41e-4 | 2.00 |
| 64 | 1.35e-4 | 2.00 |
| 128 | 3.39e-5 | 2.00 |

| Time scheme | Observed order | Expected |
|---|---:|---:|
| Implicit Euler | 1.00 | 1 |
| Crank–Nicolson | 2.00 | 2 |

The spatial study uses Crank–Nicolson with $\Delta t = 10^{-5}$ and compares with the series
solution. The temporal study uses 32 cells and compares with the exact solution of the
semi-discrete system, so that the spatial error does not enter.

At steady state the scheme differs from the parabola by exactly the constant
$f\,\Delta y^2/(8\nu)$, which comes from the wall treatment. A test checks this.

## Connection to profile identification

Early start-up profiles (for example $t = 0.02$) are not part of the model library, and the
unknown-flow detector reports them as such. Late profiles approach plane Poiseuille flow.
Because the data are noise-free, the small discretisation offset is visible to the
statistics: the full ranking prefers Couette–Poiseuille and reports `APPROXIMATE`.

## Reproduce

```bash
python -m pip install -e ".[plot]"
python examples/convergence_study.py --plot
```

```python
from mlfluiddynamics.solver import solve_channel_startup

solution = solve_channel_startup(0.1, cells=64, dt=1e-3)
print(solution.y, solution.u)
```
