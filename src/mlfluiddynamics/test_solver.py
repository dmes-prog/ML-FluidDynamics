import numpy as np
import pytest

from examples.convergence_study import orders, spatial_study, temporal_study
from mlfluiddynamics import Verdict, detect_unknown, get_case, rank_cases
from mlfluiddynamics.solver import solve_channel_startup, startup_exact


def test_series_satisfies_initial_and_boundary_conditions():
    y = np.linspace(0.0, 1.0, 51)
    assert np.abs(startup_exact(y, 0.0, terms=2000)).max() < 1e-6
    assert np.abs(startup_exact([0.0, 1.0], 0.05)).max() < 1e-12
    assert startup_exact(y, 5.0) == pytest.approx(4.0 * y * (1.0 - y), abs=1e-12)


def test_series_satisfies_the_pde():
    y, t, h = 0.3, 0.07, 1e-4
    u_t = (startup_exact(y, t + h) - startup_exact(y, t - h)) / (2 * h)
    u_yy = (startup_exact(y + h, t) - 2 * startup_exact(y, t) + startup_exact(y - h, t)) / h**2
    assert u_t == pytest.approx(u_yy + 8.0, rel=1e-5)


def test_second_order_in_space():
    cells = (16, 32, 64)
    observed = orders([1.0 / n for n in cells], spatial_study(cells, dt=2e-5))
    assert observed == pytest.approx(2.0, abs=0.05)


@pytest.mark.parametrize("theta, expected", [(1.0, 1.0), (0.5, 2.0)])
def test_order_in_time(theta, expected):
    dts = (0.1 / 100, 0.1 / 200, 0.1 / 400)
    assert orders(dts, temporal_study(theta, dts)) == pytest.approx(expected, abs=0.05)


def test_dimensional_parameters():
    kwargs = dict(nu=1e-3, forcing=0.2, height=0.05)
    sol = solve_channel_startup(0.4, cells=80, dt=1e-3, **kwargs)
    exact = startup_exact(sol.y, 0.4, **kwargs)
    assert np.abs(sol.u - exact).max() < 1e-3 * exact.max()


def test_explicit_euler_is_accurate_when_stable_and_rejects_large_steps():
    sol = solve_channel_startup(0.1, cells=20, dt=1e-3, theta=0.0)  # r = 0.4
    assert np.abs(sol.u - startup_exact(sol.y, 0.1)).max() < 5e-3
    with pytest.raises(ValueError, match="unstable"):
        solve_channel_startup(0.1, cells=20, dt=2e-3, theta=0.0)  # r = 0.8


@pytest.mark.parametrize("kwargs", [{"cells": 2}, {"dt": 0.0}, {"theta": 1.5}, {"nu": -1.0}])
def test_invalid_input(kwargs):
    with pytest.raises(ValueError):
        solve_channel_startup(0.1, **kwargs)


def test_steady_state_has_the_known_discretisation_offset():
    # for a parabola this scheme is exact up to the constant f * dy**2 / (8 nu)
    sol = solve_channel_startup(3.0, cells=40, dt=1e-2, theta=1.0)
    offset = sol.u - 4.0 * sol.y * (1.0 - sol.y)
    assert offset == pytest.approx(8.0 * (1.0 / 40) ** 2 / 8.0, rel=1e-6)


def test_steady_solver_output_fits_plane_poiseuille():
    sol = solve_channel_startup(3.0, cells=40, dt=1e-2, theta=1.0)
    fit = rank_cases(sol.y, sol.u, cases=[get_case("poiseuille_plane")], domain=(0.0, 1.0))[0]
    assert fit.params["a"] == pytest.approx(4.0, rel=2e-3)


def test_start_up_profile_is_not_in_the_model_library():
    sol = solve_channel_startup(0.02, cells=40, dt=2e-4)
    ranked = rank_cases(sol.y, sol.u, domain=(0.0, 1.0))
    assert detect_unknown(ranked, sol.y, sol.u).verdict is Verdict.UNKNOWN
