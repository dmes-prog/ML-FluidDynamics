import numpy as np
import pytest

from mlfluiddynamics import CASES, get_case

H = 1e-3
XI = np.linspace(0.05, 0.95, 19)


def d1(f, x):
    return (f(x + H) - f(x - H)) / (2 * H)


def d2(f, x):
    return (f(x + H) - 2 * f(x) + f(x - H)) / H**2


@pytest.mark.parametrize("case", list(CASES.values()), ids=lambda c: c.name)
def test_metadata_is_consistent(case):
    n = case.n_params
    assert len(case.lower) == len(case.upper) == len(case.sample_ranges) == n
    assert set(case.amplitude_params) <= set(case.param_names)
    for start in case.starts:
        assert len(start) == n
        assert all(lo <= v <= hi for v, lo, hi in zip(start, case.lower, case.upper))
    for (lo, hi), blo, bhi in zip(case.sample_ranges, case.lower, case.upper):
        assert blo <= lo < hi <= bhi


@pytest.mark.parametrize("case", list(CASES.values()), ids=lambda c: c.name)
def test_profile_is_finite_on_unit_interval(case):
    rng = np.random.default_rng(0)
    for _ in range(20):
        u = case.evaluate(np.linspace(0, 1, 101), case.sample_params(rng))
        assert np.all(np.isfinite(u))


def test_couette_solves_its_ode():
    c = get_case("couette")
    f = lambda x: c.evaluate(x, (2.0,))
    assert np.allclose(d2(f, XI), 0.0, atol=1e-4)
    assert f(0.0) == 0.0 and f(1.0) == pytest.approx(2.0)


def test_plane_poiseuille_solves_its_ode():
    c = get_case("poiseuille_plane")
    f = lambda x: c.evaluate(x, (3.0,))
    assert np.allclose(d2(f, XI), -6.0, atol=1e-4)
    assert f(0.0) == 0.0 and f(1.0) == 0.0


def test_couette_poiseuille_solves_its_ode():
    c = get_case("couette_poiseuille")
    f = lambda x: c.evaluate(x, (1.5, 2.0))
    assert np.allclose(d2(f, XI), -4.0, atol=1e-4)
    assert f(0.0) == 0.0 and f(1.0) == pytest.approx(1.5)


def test_hagen_poiseuille_solves_pipe_equation():
    c = get_case("hagen_poiseuille")
    f = lambda x: c.evaluate(x, (2.0,))
    residual = d2(f, XI) + d1(f, XI) / XI
    assert np.allclose(residual, -8.0, atol=1e-3)
    assert f(1.0) == 0.0 and f(0.0) == 2.0


def test_stokes_first_solves_diffusion_similarity_ode():
    c = get_case("stokes_first")
    delta = 0.3
    f = lambda x: c.evaluate(x, (1.0, delta))
    residual = d2(f, XI) + 2 * XI / delta**2 * d1(f, XI)
    assert np.allclose(residual, 0.0, atol=1e-3)
    assert f(0.0) == pytest.approx(1.0)


def test_laplace_slice_solves_separated_equation():
    c = get_case("laplace_dirichlet")
    f = lambda x: c.evaluate(x, (1.7,))
    assert np.allclose(d2(f, XI), np.pi**2 * f(XI), atol=1e-3)
    assert f(0.0) == 0.0 and f(1.0) == pytest.approx(1.7)


def test_stokes_second_decays_and_respects_phase():
    c = get_case("stokes_second")
    assert c.evaluate(0.0, (2.0, 0.2, 0.0)) == pytest.approx(2.0)
    assert c.evaluate(0.0, (2.0, 0.2, np.pi / 2)) == pytest.approx(0.0, abs=1e-12)
    far = c.evaluate(1.0, (1.0, 0.1, 0.3))
    assert abs(far) < 1e-3


def test_power_law_is_monotone_and_vanishes_at_wall():
    c = get_case("power_law")
    u = c.evaluate(np.linspace(0, 1, 50), (1.0, 1 / 7))
    assert u[0] == 0.0 and u[-1] == pytest.approx(1.0)
    assert np.all(np.diff(u) > 0)


def test_unknown_case_has_helpful_error():
    with pytest.raises(KeyError, match="available"):
        get_case("does_not_exist")
