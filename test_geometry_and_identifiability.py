import numpy as np
import pytest

from mlfluiddynamics import get_case, rank_cases
from mlfluiddynamics.cli import main
from mlfluiddynamics.evaluation import evaluate

X = np.linspace(0.0, 1.0, 41)


def _fit(name, x, u):
    return rank_cases(x, u, cases=[get_case(name)])[0]


@pytest.mark.parametrize("name, params, geometry", [
    ("couette", (1.0,), "pipe_axis"),
    ("poiseuille_plane", (1.0,), "pipe_wall"),
    ("hagen_poiseuille", (1.0,), "channel"),
    ("poiseuille_plane", (1.0,), "half_channel"),
    ("womersley", (1.0, 3.0, 0.0), "channel"),
])
def test_invalid_combination_is_rejected(name, params, geometry):
    fit = _fit(name, X, get_case(name).evaluate(X, params))
    with pytest.raises(ValueError, match="not valid"):
        evaluate(fit, geometry=geometry)


def test_half_channel_uses_full_channel_flow_rate_and_diameter():
    # wall at 0, symmetry plane at h_half = 1, mu = rho = 1, G = 2: u = y (2 - y)
    fit = _fit("couette_poiseuille", X, X * (2.0 - X))
    ev = evaluate(fit, geometry="half_channel", viscosity=1.0, density=1.0, n_samples=0)
    assert ev["mean_velocity"].value == pytest.approx(2.0 / 3.0, rel=1e-6)
    assert ev["flow_rate"].value == pytest.approx(4.0 / 3.0, rel=1e-6)
    assert ev["reynolds_number"].value == pytest.approx(8.0 / 3.0, rel=1e-6)
    assert ev["pressure_gradient"].value == pytest.approx(2.0, rel=1e-6)
    assert ev["wall_shear_stress_0"].value == pytest.approx(2.0, rel=1e-6)
    assert "wall_shear_stress_1" not in ev.quantities
    assert any("half_channel" in n for n in evaluate(fit, n_samples=0).notes)


def test_half_channel_needs_a_symmetric_profile():
    fit = _fit("couette_poiseuille", X, get_case("couette_poiseuille").evaluate(X, (1.0, 0.2)))
    with pytest.raises(ValueError, match="zero slope"):
        evaluate(fit, geometry="half_channel")


def test_poorly_identifiable_parameters_are_reported():
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 1.0, 30)
    u = get_case("womersley").evaluate(x, (1.0, 0.5, 0.0))
    fit = _fit("womersley", x, u + rng.normal(0.0, 0.02 * np.abs(u).max(), x.size))
    assert fit.identifiability_warnings()
    assert any("identifiable" in n for n in evaluate(fit, n_samples=0).notes)
    clean = _fit("poiseuille_plane", x, 4.0 * x * (1.0 - x))
    assert clean.identifiability_warnings() == []


def test_cli_rejects_invalid_geometry(tmp_path, capsys):
    path = tmp_path / "p.csv"
    np.savetxt(path, np.column_stack([X, X]), delimiter=",", header="x,u", comments="")
    assert main([str(path), "--cases", "couette", "--evaluate", "--geometry", "pipe_axis"]) == 1
    assert "not valid" in capsys.readouterr().err
