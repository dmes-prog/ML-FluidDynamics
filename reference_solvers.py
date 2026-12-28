"""Independent numerical reference solutions (share no code with mlfluiddynamics.cases).

* ``womersley_fd``: Crank-Nicolson finite-difference time integration of the pulsatile pipe-flow PDE
  u_t = G cos(w t) + nu (u_rr + u_r / r), u(R) = 0, marched to the periodic state.
* ``blasius_bvp``: boundary-value solution (``scipy.integrate.solve_bvp``) of the Blasius equation, which is
  independent of the initial-value shooting used for the tabulated profile in ``mlfluiddynamics.cases``.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import lu_factor, lu_solve


def womersley_fd(alpha: float, phases, n_r: int = 200, steps_per_period: int = 4000, n_periods: int = 12):
    """Periodic velocity profiles u(r/R) at the given phases (radians) for R = nu = G = 1, omega = alpha**2.

    Returns ``r, profiles`` with ``profiles[i]`` the profile at phase ``phases[i]`` (u = Re[...] convention of
    forcing G cos(omega t), i.e. phase 0 is the maximum of the pressure gradient).
    """
    omega = alpha**2
    period = 2.0 * np.pi / omega
    dt = period / steps_per_period
    h = 1.0 / n_r
    r = np.linspace(0.0, 1.0, n_r + 1)
    n = n_r  # unknowns u_0 .. u_{n-1}; u_n = 0 (wall)
    lap = np.zeros((n, n))
    lap[0, 0], lap[0, 1] = -4.0 / h**2, 4.0 / h**2  # axis: u_rr + u_r/r -> 2 u_rr
    for i in range(1, n):
        lo = 1.0 / h**2 - 1.0 / (2.0 * r[i] * h)
        hi = 1.0 / h**2 + 1.0 / (2.0 * r[i] * h)
        lap[i, i] = -2.0 / h**2
        lap[i, i - 1] = lo
        if i + 1 < n:
            lap[i, i + 1] = hi
    eye = np.eye(n)
    lu = lu_factor(eye - 0.5 * dt * lap)
    rhs_mat = eye + 0.5 * dt * lap
    u = np.zeros(n)
    want = {int(round(p % (2 * np.pi) / (2 * np.pi) * steps_per_period)) % steps_per_period: i
            for i, p in enumerate(phases)}
    out = [None] * len(phases)
    t = 0.0
    for period_idx in range(n_periods):
        for k in range(steps_per_period):
            if period_idx == n_periods - 1 and k in want:
                out[want[k]] = np.append(u, 0.0)
            f = 0.5 * (np.cos(omega * t) + np.cos(omega * (t + dt)))
            u = lu_solve(lu, rhs_mat @ u + dt * f)
            t += dt
    return r, np.array(out)


def blasius_bvp(eta_max: float = 14.0, n: int = 4001):
    """f'(eta) from the Blasius boundary-value problem (f''' + f f''/2 = 0)."""
    def rhs(_x, y):
        return np.vstack([y[1], y[2], -0.5 * y[0] * y[2]])

    def bc(ya, yb):
        return np.array([ya[0], ya[1], yb[1] - 1.0])

    eta = np.linspace(0.0, eta_max, n)
    guess = np.vstack([eta - 1.0 + np.exp(-eta), 1.0 - np.exp(-eta), np.exp(-eta)])
    sol = solve_bvp(rhs, bc, eta, guess, tol=1e-10, max_nodes=200000)
    if not sol.success:
        raise RuntimeError("Blasius BVP did not converge")
    return eta, sol.sol(eta)[1], float(sol.sol(0.0)[2])
