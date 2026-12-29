"""Validation against independent numerical solutions.

The "measurements" below come from numerical solvers that share no code with
the analytical profile library: a finite-difference time integration of the
diffusion equation, a 2-D finite-difference Laplace solver and a 1-D
mixing-length RANS model with a viscous sub-layer. Measurement noise and
scattered probe positions are added on top.
"""

import numpy as np
import pytest
from scipy.linalg import solve_banded
from scipy.sparse import identity, kron, diags
from scipy.sparse.linalg import spsolve

from mlfluiddynamics import evaluate, get_case, rank_cases


def interp_samples(y, u, n, noise, seed, length):
    rng = np.random.default_rng(seed)
    pos = np.sort(np.concatenate(([0.0], rng.uniform(0, 1, n - 2), [1.0])))
    vals = np.interp(pos, y, u)
    vals = vals + rng.normal(0, noise * np.max(np.abs(vals)), n)
    return pos * length, vals


# --- Stokes' first problem: implicit-Euler finite differences ----------------------------------

def stokes_first_numeric(nu=0.01, t_end=1.5625, n=801, dt=1e-4):
    y = np.linspace(0.0, 1.0, n)
    h = y[1] - y[0]
    m = n - 2  # interior unknowns, u(0)=1, u(1)=0
    r = nu * dt / h**2
    ab = np.zeros((3, m))
    ab[0, 1:] = -r
    ab[1, :] = 1 + 2 * r
    ab[2, :-1] = -r
    u = np.zeros(n)
    u[0] = 1.0
    for _ in range(int(round(t_end / dt))):
        rhs = u[1:-1].copy()
        rhs[0] += r * 1.0  # Dirichlet value at y = 0
        u[1:-1] = solve_banded((1, 1), ab, rhs)
    return y, u


def test_stokes_first_problem_from_finite_differences():
    nu, t_end = 0.01, 1.5625
    delta_exact = 2 * np.sqrt(nu * t_end)  # = 0.25
    y, u = stokes_first_numeric(nu, t_end)
    x, vals = interp_samples(y, u, n=40, noise=0.003, seed=0, length=1.0)
    ranking = rank_cases(x, vals)
    best = ranking[0]
    assert best.case.name == "stokes_first"
    assert best.params["delta"] == pytest.approx(delta_exact, rel=0.03)
    # wall shear rate from the fit vs. the one-sided 4th-order gradient of the numerical solution
    h = y[1] - y[0]
    numeric = -np.dot([-25, 48, -36, 16, -3], u[:5]) / (12 * h)
    assert evaluate(best)["wall_shear_rate_0"].value == pytest.approx(numeric, rel=0.03)


# --- Laplace equation on the unit square ------------------------------------------------------

def laplace_numeric(n=101):
    h = 1.0 / (n - 1)
    m = n - 2
    d2 = diags(np.array([1.0, -2.0, 1.0]), [-1, 0, 1], shape=(m, m)) / h**2
    lap = kron(identity(m), d2) + kron(d2, identity(m))
    xs = np.linspace(0, 1, n)[1:-1]
    rhs = np.zeros((m, m))  # index [iy, ix]
    rhs[-1, :] -= np.sin(np.pi * xs) / h**2  # u(x, 1) = sin(pi x)
    sol = spsolve(lap.tocsc(), rhs.ravel()).reshape(m, m)
    full = np.zeros((n, n))
    full[1:-1, 1:-1] = sol
    full[-1, :] = np.sin(np.pi * np.linspace(0, 1, n))
    return np.linspace(0, 1, n), full  # full[iy, ix]


def test_laplace_dirichlet_from_finite_differences():
    grid, field = laplace_numeric(101)
    centre = field[:, 50]  # x = 1/2
    analytic = np.sinh(np.pi * grid) / np.sinh(np.pi)
    assert np.max(np.abs(centre - analytic)) < 5e-4  # discretisation error only
    x, vals = interp_samples(grid, centre, n=40, noise=0.003, seed=1, length=1.0)
    best = rank_cases(x, vals)[0]
    assert best.case.name == "laplace_dirichlet"
    assert best.params["a"] == pytest.approx(1.0, rel=0.02)


# --- turbulent channel: mixing-length model with van Driest damping -----------------------------

def mixing_length_channel(re_tau, n=6000, kappa=0.41, a_plus=26.0):
    """Half channel, wall at y = 0, centreline at y = 1, u_tau = delta = 1."""
    nu = 1.0 / re_tau
    y = 1.0 - np.cos(0.5 * np.pi * np.linspace(0, 1, n))  # clustered at the wall
    mix = kappa * y * (1.0 - np.exp(-y * re_tau / a_plus))
    tau = 1.0 - y
    dudy = 2.0 * tau / (nu + np.sqrt(nu**2 + 4.0 * mix**2 * tau))
    u = np.concatenate(([0.0], np.cumsum(0.5 * (dudy[1:] + dudy[:-1]) * np.diff(y))))
    return y, u


@pytest.mark.parametrize("re_tau", [1000, 5000, 20000])
def test_turbulent_profile_is_identified_as_power_law(re_tau):
    y, u = mixing_length_channel(re_tau)
    # probes spread uniformly over the half channel
    x, vals = interp_samples(y, u, n=30, noise=0.005, seed=2, length=1.0)
    ranking = rank_cases(x, vals)
    assert ranking[0].case.name == "power_law"
    # the exponent of the equivalent power law drops from ~1/10 to ~1/13 over this Re range
    assert 0.05 < ranking[0].params["p"] < 0.25

    bulk_numeric = np.trapezoid(u, y)  # half-channel mean velocity
    ev = evaluate(ranking[0], geometry="channel")
    assert ev["mean_velocity"].value == pytest.approx(bulk_numeric, rel=0.05)


def test_power_law_exponent_decreases_with_reynolds_number():
    """Known physical trend: the equivalent exponent falls as Re_tau grows."""
    exps = []
    for re_tau in (1000, 5000, 20000):
        y, u = mixing_length_channel(re_tau)
        x, vals = interp_samples(y, u, n=30, noise=0.005, seed=2, length=1.0)
        exps.append(rank_cases(x, vals)[0].params["p"])
    assert exps[0] > exps[1] > exps[2]


# --- Blasius boundary layer and Womersley flow ----------------------------------------------------

def test_blasius_profile_matches_literature_values_and_independent_bvp_solution():
    from examples.reference_solvers import blasius_bvp
    from mlfluiddynamics.cases import _blasius_table

    eta, fp, fpp0 = blasius_bvp()
    assert fpp0 == pytest.approx(0.33206, abs=2e-5)  # classical wall-shear constant
    for e, ref in ((1.0, 0.32979), (2.0, 0.62977), (4.0, 0.95552)):  # tabulated f'(eta)
        assert np.interp(e, eta, fp) == pytest.approx(ref, abs=2e-5)
    t_eta, t_fp, eta99 = _blasius_table()
    assert eta99 == pytest.approx(4.91, abs=0.01)
    assert np.max(np.abs(np.interp(eta, t_eta, t_fp) - fp)) < 1e-6


def test_blasius_data_from_the_bvp_solution_is_identified():
    from examples.reference_solvers import blasius_bvp

    eta, fp, _ = blasius_bvp()
    delta, eta99 = 0.6, 4.91
    x = np.linspace(0.0, 1.0, 40)
    u = 2.0 * np.interp(eta99 * x / delta, eta, fp)
    ranked = rank_cases(x + 0.0, u + np.random.default_rng(0).normal(0, 0.004, x.size))
    assert ranked[0].case.name == "blasius"
    assert ranked[0].params["delta"] == pytest.approx(delta, rel=0.05)


@pytest.mark.parametrize("alpha", [3.0, 6.0])
def test_womersley_profile_matches_finite_difference_solution(alpha):
    from examples.reference_solvers import womersley_fd

    phases = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    r, profiles = womersley_fd(alpha, phases, n_r=200, steps_per_period=2000, n_periods=10)
    case = get_case("womersley")
    for prof, phi in zip(profiles, phases):
        analytic = case.evaluate(r, (0.25, alpha, phi))  # a = G/4, phi = omega t
        assert np.max(np.abs(prof - analytic)) < 5e-4 * np.max(np.abs(analytic))


def test_womersley_snapshot_from_finite_differences_is_identified():
    from examples.reference_solvers import womersley_fd

    alpha, phase = 6.0, 0.6
    r, profiles = womersley_fd(alpha, [phase], n_r=200, steps_per_period=2000, n_periods=10)
    x = np.linspace(0.0, 1.0, 40)
    u = np.interp(x, r, profiles[0]) + np.random.default_rng(1).normal(0, 0.003 * np.max(np.abs(profiles[0])), x.size)
    ranked = rank_cases(x, u)
    assert ranked[0].case.name == "womersley"
    assert ranked[0].params["alpha"] == pytest.approx(alpha, rel=0.08)
    # (a, phi) and (-a, phi + pi) describe the same profile; compare in the convention a > 0
    a, phi = ranked[0].params["a"], ranked[0].params["phi"]
    if a < 0:
        phi += np.pi
    assert (phi - phase + np.pi) % (2 * np.pi) - np.pi == pytest.approx(0.0, abs=0.1)
