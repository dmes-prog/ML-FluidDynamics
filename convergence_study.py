"""Grid and time-step convergence of the channel start-up solver.

    python examples/convergence_study.py          # print the tables
    python examples/convergence_study.py --plot   # also write docs/solver_convergence.png

Spatial study: Crank-Nicolson with a very small time step, compared with the analytical
series solution. Temporal study: fixed grid, compared with the *exact* solution of the
semi-discrete system (matrix exponential), so that the spatial error does not enter.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from mlfluiddynamics.solver import solve_channel_startup, startup_exact

T = 0.1
CELLS = (8, 16, 32, 64, 128)
DTS = tuple(T / n for n in (50, 100, 200, 400, 800))
TIME_CELLS = 32
SCHEMES = {"implicit Euler": 1.0, "Crank-Nicolson": 0.5}


def rms(error) -> float:
    return float(np.sqrt(np.mean(np.asarray(error) ** 2)))


def semi_discrete_exact(cells: int, t: float, forcing: float = 8.0) -> np.ndarray:
    """Exact-in-time solution of du/dt = A u + f for the finite-volume matrix A (nu = h = 1)."""
    a = np.diag(np.full(cells, -2.0)) + np.diag(np.ones(cells - 1), 1) + np.diag(np.ones(cells - 1), -1)
    a[0, 0] = a[-1, -1] = -3.0
    a *= cells**2
    steady = np.linalg.solve(a, -np.full(cells, forcing))
    return steady - expm(a * t) @ steady


def spatial_study(cells=CELLS, dt: float = 1e-5):
    errors = []
    for n in cells:
        sol = solve_channel_startup(T, cells=n, dt=dt, theta=0.5)
        errors.append(rms(sol.u - startup_exact(sol.y, T)))
    return errors


def temporal_study(theta: float, dts=DTS, cells: int = TIME_CELLS):
    reference = semi_discrete_exact(cells, T)
    return [rms(solve_channel_startup(T, cells=cells, dt=dt, theta=theta).u - reference) for dt in dts]


def orders(sizes, errors):
    """Observed order between successive refinements."""
    s, e = np.asarray(sizes, float), np.asarray(errors, float)
    return np.log(e[:-1] / e[1:]) / np.log(s[:-1] / s[1:])


def _table(title, label, sizes, values, errors):
    print(f"\n{title}\n{label:>10} {'RMS error':>12} {'order':>7}")
    for value, err, order in zip(values, errors, [None, *orders(sizes, errors)]):
        print(f"{value:>10} {err:>12.3e} " + (f"{order:>7.3f}" if order is not None else f"{'-':>7}"))


def plot(space, time, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#2a78d6", "#eb6834")
    fig, (left, right, profiles) = plt.subplots(1, 3, figsize=(13, 3.9), facecolor="#fcfcfb")
    dy = 1.0 / np.array(CELLS)
    left.loglog(dy, space, "o-", color=colors[0], lw=2, ms=7)
    left.loglog(dy, space[-1] * (dy / dy[-1]) ** 2, "--", color="#8a8984", lw=1)
    left.text(dy[1], space[-1] * (dy[1] / dy[-1]) ** 2 * 0.45, "slope 2", color="#52514e")
    left.set(title="Grid refinement", xlabel="cell size Δy", ylabel="RMS error")
    for (name, errors), color in zip(time.items(), colors):
        right.loglog(DTS, errors, "o-", color=color, lw=2, ms=7, label=name)
    right.set(title="Time-step refinement", xlabel="time step Δt")
    right.set_xticks(DTS[::2], [f"{dt:g}" for dt in DTS[::2]])
    right.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    right.legend(frameon=False)
    y = np.linspace(0.0, 1.0, 201)
    for t in (0.02, 0.05, 0.1, 0.3):
        profiles.plot(startup_exact(y, t), y, color="#52514e", lw=1)
        sol = solve_channel_startup(t, cells=20, dt=1e-3)
        profiles.plot(sol.u, sol.y, "o", color=colors[0], ms=4)
        profiles.text(startup_exact(0.5, t) + 0.02, 0.5, f"t={t}", color="#52514e", va="center", fontsize=8)
    profiles.set(title="Profiles: series (line), solver (dots)", xlabel="velocity u", ylabel="y", xlim=(0, 1.15))
    for ax in (left, right, profiles):
        ax.set_facecolor("#fcfcfb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color="#e4e3df", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", action="store_true", help="write docs/solver_convergence.png")
    args = parser.parse_args()

    space = spatial_study()
    _table("Grid refinement (Crank-Nicolson, dt = 1e-5)", "cells", [1.0 / n for n in CELLS], CELLS, space)
    time = {}
    for name, theta in SCHEMES.items():
        time[name] = temporal_study(theta)
        _table(f"Time-step refinement, {name} ({TIME_CELLS} cells)", "dt", DTS,
               [f"{dt:.2e}" for dt in DTS], time[name])
    if args.plot:
        path = Path(__file__).resolve().parents[1] / "docs" / "solver_convergence.png"
        plot(space, time, path)
        print(f"\nplot written to {path}")


if __name__ == "__main__":
    main()
