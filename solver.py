"""Finite-volume solver for the start-up of a laminar plane channel flow.

A fluid at rest between two walls is set in motion by a constant pressure gradient::

    du/dt = nu * d2u/dy2 + f,     u(0, t) = u(h, t) = 0,     u(y, 0) = 0

where ``f = G / rho`` (``G = -dp/dx``). Space is discretised with cell-centred finite
volumes on a uniform grid, time with the theta scheme (``theta = 0`` explicit Euler,
``0.5`` Crank-Nicolson, ``1`` implicit Euler). :func:`startup_exact` is the Fourier
series solution of the same problem, used to verify the solver.

This module deliberately shares no code with :mod:`mlfluiddynamics.cases`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

__all__ = ["ChannelSolution", "solve_channel_startup", "startup_exact"]


@dataclass(frozen=True)
class ChannelSolution:
    """Velocity at the cell centres ``y`` at time ``t``."""

    y: np.ndarray
    u: np.ndarray
    t: float
    dt: float
    steps: int


def _check_positive(**values) -> None:
    for name, value in values.items():
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a finite positive value, got {value}")


def _diffusion_bands(n: int) -> np.ndarray:
    """Tridiagonal FV operator (without ``nu / dy**2``) in ``solve_banded`` layout.

    Interior cells see two neighbours. A wall cell has its wall face only half a cell
    away, so the wall flux is ``u_cell / (dy / 2)`` and the diagonal entry becomes -3.
    """
    bands = np.zeros((3, n))
    bands[0, 1:] = 1.0
    bands[1, :] = -2.0
    bands[1, [0, -1]] = -3.0
    bands[2, :-1] = 1.0
    return bands


def _apply(bands: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = bands[1] * u
    out[:-1] += bands[0, 1:] * u[1:]
    out[1:] += bands[2, :-1] * u[:-1]
    return out


def solve_channel_startup(
    t: float,
    *,
    cells: int = 64,
    dt: float = 1e-3,
    theta: float = 0.5,
    nu: float = 1.0,
    forcing: float = 8.0,
    height: float = 1.0,
) -> ChannelSolution:
    """Integrate from rest up to time ``t``.

    ``dt`` is the largest allowed step; it is reduced so that an integer number of
    steps ends exactly at ``t``. With the default values the steady state is
    ``u = 4 y (1 - y)``.

    Schemes with ``theta < 0.5`` are only stable for small steps and raise
    ``ValueError`` if ``nu * dt / dy**2 > 1 / (2 - 4 * theta)``. Crank-Nicolson is
    stable for any step but can oscillate when the step is large.
    """
    _check_positive(t=t, dt=dt, nu=nu, height=height)
    if not np.isfinite(forcing):
        raise ValueError("forcing must be finite")
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must be between 0 and 1")
    if not isinstance(cells, (int, np.integer)) or cells < 3:
        raise ValueError("cells must be an integer of at least 3")

    dy = height / cells
    steps = max(1, int(np.ceil(t / dt - 1e-9)))
    step = t / steps
    r = nu * step / dy**2
    if theta < 0.5 and r > 1.0 / (2.0 - 4.0 * theta) + 1e-12:
        limit = dy**2 / (nu * (2.0 - 4.0 * theta))
        raise ValueError(f"unstable time step: dt = {step:.3g} exceeds the limit {limit:.3g}")

    operator = _diffusion_bands(cells)
    implicit = -theta * r * operator
    implicit[1] += 1.0

    u = np.zeros(cells)
    for _ in range(steps):
        rhs = u + (1.0 - theta) * r * _apply(operator, u) + step * forcing
        u = solve_banded((1, 1), implicit, rhs) if theta > 0 else rhs

    y = (np.arange(cells) + 0.5) * dy
    return ChannelSolution(y=y, u=u, t=float(t), dt=step, steps=steps)


def startup_exact(
    y,
    t: float,
    *,
    nu: float = 1.0,
    forcing: float = 8.0,
    height: float = 1.0,
    terms: int = 200,
) -> np.ndarray:
    """Series solution of the start-up problem (odd sine modes)::

        u = f y (h - y) / (2 nu)
            - sum_{n odd} 4 f h^2 / (nu pi^3 n^3) sin(n pi y / h) exp(-nu n^2 pi^2 t / h^2)
    """
    _check_positive(nu=nu, height=height)
    if not (np.isfinite(t) and t >= 0):
        raise ValueError("t must be finite and non-negative")
    y = np.asarray(y, dtype=float)
    n = np.arange(1, 2 * terms, 2, dtype=float)
    steady = forcing * y * (height - y) / (2.0 * nu)
    amplitude = 4.0 * forcing * height**2 / (nu * np.pi**3 * n**3)
    decay = np.exp(-nu * (n * np.pi / height) ** 2 * t)
    modes = np.sin(np.multiply.outer(y, n * np.pi / height))
    return steady - modes @ (amplitude * decay)
