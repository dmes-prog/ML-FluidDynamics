import numpy as np
import pytest

from mlfluiddynamics import CASES, evaluate, rank_cases, simulate
from mlfluiddynamics.cli import main
from mlfluiddynamics.io import save_csv


def best_fit(name, params, length, n=60, noise=0.0, seed=0):
    x, u, _ = simulate(CASES[name], params, n=n, noise=noise, rng=seed, length=length)
    return rank_cases(x, u, cases=[CASES[name]])[0]


def test_plane_poiseuille_reference_values():
    a, h, mu = 2.0, 0.02, 1e-3
    ev = evaluate(best_fit("poiseuille_plane", (a,), h), viscosity=mu, density=1000.0, conduit_length=5.0)
    assert ev.geometry == "channel"
    assert ev["mean_velocity"].value == pytest.approx(a / 6, rel=1e-5)
    assert ev["flow_rate"].value == pytest.approx(a / 6 * h, rel=1e-5)
    assert ev["wall_shear_rate_0"].value == pytest.approx(a / h, rel=1e-4)
    assert ev["wall_shear_rate_1"].value == pytest.approx(a / h, rel=1e-4)
    assert ev["wall_shear_stress_0"].value == pytest.approx(mu * a / h, rel=1e-4)
    assert ev["pressure_gradient"].value == pytest.approx(2 * mu * a / h**2, rel=1e-5)
    assert ev["pressure_drop"].value == pytest.approx(5.0 * 2 * mu * a / h**2, rel=1e-5)
    assert ev["reynolds_number"].value == pytest.approx(1000.0 * (a / 6) * 2 * h / mu, rel=1e-5)


def test_hagen_poiseuille_reference_values():
    a, radius, mu = 0.8, 0.025, 1.8e-5
    ev = evaluate(best_fit("hagen_poiseuille", (a,), radius), viscosity=mu)
    assert ev.geometry == "pipe_axis"
    assert ev["mean_velocity"].value == pytest.approx(a / 2, rel=1e-5)
    assert ev["flow_rate"].value == pytest.approx(a / 2 * np.pi * radius**2, rel=1e-5)
    assert ev["wall_shear_rate_0"].value == pytest.approx(2 * a / radius, rel=1e-4)
    assert ev["pressure_gradient"].value == pytest.approx(4 * mu * a / radius**2, rel=1e-5)


def test_couette_reference_values():
    u_wall, h = 1.5, 0.01
    ev = evaluate(best_fit("couette", (u_wall,), h))
    assert ev["mean_velocity"].value == pytest.approx(u_wall / 2, rel=1e-5)
    assert ev["wall_shear_rate_0"].value == pytest.approx(u_wall / h, rel=1e-4)
    assert ev["wall_shear_rate_1"].value == pytest.approx(u_wall / h, rel=1e-4)
    assert "pressure_gradient" not in ev.quantities


def test_couette_poiseuille_gradient_uses_the_poiseuille_amplitude():
    a, b, h, mu = 1.0, 2.5, 0.01, 2e-3
    ev = evaluate(best_fit("couette_poiseuille", (a, b), h), viscosity=mu)
    assert ev["pressure_gradient"].value == pytest.approx(2 * mu * b / h**2, rel=1e-4)
    # shear rates of the two walls differ: du/dy(0) = (a + b)/h, |du/dy(1)| = |a - b|/h
    assert ev["wall_shear_rate_0"].value == pytest.approx((a + b) / h, rel=1e-4)
    assert ev["wall_shear_rate_1"].value == pytest.approx(abs(a - b) / h, rel=1e-4)


@pytest.mark.parametrize("geometry,factor", [("pipe_wall", None), ("channel", None)])
def test_power_law_bulk_velocity_matches_closed_form(geometry, factor):
    a, p, length = 12.0, 1 / 7, 0.1
    ev = evaluate(best_fit("power_law", (a, p), length), geometry=geometry)
    exact = 2 * a / ((p + 1) * (p + 2)) if geometry == "pipe_wall" else a / (p + 1)
    assert ev["mean_velocity"].value == pytest.approx(exact, rel=2e-3)
    assert not any(k.startswith("wall_shear") for k in ev.quantities)
    assert any("infinite wall gradient" in n for n in ev.notes)


def test_stokes_first_wall_shear_rate_closed_form():
    a, delta, length = 1.2, 0.25, 0.5
    ev = evaluate(best_fit("stokes_first", (a, delta), length))
    assert ev["wall_shear_rate_0"].value == pytest.approx(2 * a / (delta * np.sqrt(np.pi) * length), rel=1e-3)
    assert "mean_velocity" not in ev.quantities


def test_laplace_has_no_through_flow_quantities():
    ev = evaluate(best_fit("laplace_dirichlet", (1.3,), 1.0))
    assert ev.quantities == {}
    assert ev.notes


def test_missing_viscosity_is_reported():
    ev = evaluate(best_fit("poiseuille_plane", (2.0,), 0.02))
    assert "wall_shear_stress_0" not in ev.quantities
    assert any("viscosity" in n for n in ev.notes)


def test_reversed_flow_keeps_sign_of_flow_rate_but_not_of_shear_rate():
    x, u, _ = simulate(CASES["poiseuille_plane"], (2.0,), n=50, length=0.02)
    res = rank_cases(x, -u, cases=[CASES["poiseuille_plane"]])[0]
    ev = evaluate(res)
    assert ev["flow_rate"].value < 0
    assert ev["wall_shear_rate_0"].value > 0


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError, match="geometry"):
        evaluate(best_fit("couette", (1.0,), 1.0), geometry="sphere")


def test_uncertainty_covers_the_truth():
    """~95 % of 2-sigma intervals around the flow rate must contain the true value."""
    a, h = 2.0, 0.02
    truth = a / 6 * h
    hits, trials = 0, 80
    for seed in range(trials):
        res = best_fit("poiseuille_plane", (a,), h, n=30, noise=0.02, seed=seed)
        q = evaluate(res, n_samples=200, seed=seed)["flow_rate"]
        hits += abs(q.value - truth) <= 2.0 * q.std
    assert hits / trials >= 0.88


def test_uncertainty_shrinks_with_more_points():
    stds = []
    for n in (15, 60, 240):
        res = best_fit("poiseuille_plane", (2.0,), 0.02, n=n, noise=0.02, seed=1)
        stds.append(evaluate(res, n_samples=300)["flow_rate"].std)
    assert stds[0] > stds[1] > stds[2]


def test_cli_evaluate(tmp_path, capsys):
    x, u, _ = simulate(CASES["hagen_poiseuille"], (0.8,), n=40, noise=0.003, rng=1, length=0.025)
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--evaluate", "--viscosity", "1.8e-5", "--density", "1.2"]) == 0
    out = capsys.readouterr().out
    assert "flow_rate" in out and "pressure_gradient" in out and "reynolds_number" in out


# minimum coverage: measured 94.5 % / 92.5 % with the t scaling, 89.5 % / 91.0 % without
@pytest.mark.parametrize("n_points,minimum", [(8, 0.92), (18, 0.91)])
def test_intervals_of_a_two_parameter_case_cover_the_truth_with_few_points(n_points, minimum):
    """95 % intervals of Couette-Poiseuille (correlated a, b) must hold for small data sets.

    Without the Student-t scaling of the Monte-Carlo draws, the coverage of the pressure gradient was
    about 91 % for 18 points; the estimated noise level is itself uncertain with few points.
    """
    case = CASES["couette_poiseuille"]
    a, b, h, mu = 0.40, 0.90, 0.005, 0.10
    truth = {"pressure_gradient": 2 * mu * b / h**2, "flow_rate": (a / 2 + b / 6) * h}
    hits = dict.fromkeys(truth, 0)
    trials = 200
    for seed in range(trials):
        x, u, _ = simulate(case, (a, b), n=n_points, noise=0.02, rng=seed, random_x=True, length=h)
        ev = evaluate(rank_cases(x, u, cases=[case])[0], viscosity=mu, n_samples=300, seed=seed)
        for name, value in truth.items():
            hits[name] += ev[name].low <= value <= ev[name].high
    for name in truth:
        assert hits[name] / trials >= minimum, (name, hits[name] / trials)


def test_interval_is_wider_for_fewer_points():
    widths = []
    for n_points in (8, 80):
        x, u, _ = simulate(CASES["poiseuille_plane"], (2.0,), n=n_points, noise=0.02, rng=3, length=0.02)
        q = evaluate(rank_cases(x, u, cases=[CASES["poiseuille_plane"]])[0], n_samples=2000)["flow_rate"]
        widths.append((q.high - q.low) / abs(q.value))
    assert widths[0] > 2 * widths[1]



@pytest.mark.parametrize(
    "kwargs",
    [
        {"viscosity": 0.0},
        {"viscosity": -1.0},
        {"density": 0.0},
        {"conduit_length": -2.0},
        {"n_samples": -1},
    ],
)
def test_evaluate_rejects_invalid_physical_inputs(kwargs):
    res = best_fit("poiseuille_plane", (2.0,), 0.02, n=30, noise=0.01, seed=2)
    with pytest.raises(ValueError):
        evaluate(res, **kwargs)
