import numpy as np
import pytest

from mlfluiddynamics.cases import get_case
from mlfluiddynamics.cli import main
from mlfluiddynamics.evaluation import evaluate
from mlfluiddynamics.fitting import prepare, rank_cases


def _fit(name, x, u, **kwargs):
    return rank_cases(x, u, cases=[get_case(name)], **kwargs)[0]


def _inner_poiseuille():
    x = np.linspace(0.1, 0.9, 41)  # probe does not reach the walls
    return x, 4.0 * x * (1.0 - x)  # walls at 0 and 1, G = 8 for mu = 1


def test_domain_recovers_values_when_walls_are_not_measured():
    x, u = _inner_poiseuille()
    ev = evaluate(_fit("poiseuille_plane", x, u, domain=(0.0, 1.0)), viscosity=1.0, n_samples=0)
    assert ev["pressure_gradient"].value == pytest.approx(8.0, rel=1e-6)
    assert ev["wall_shear_stress_0"].value == pytest.approx(4.0, rel=1e-6)
    assert ev["mean_velocity"].value == pytest.approx(2.0 / 3.0, rel=1e-6)
    assert rank_cases(x, u, domain=(0.0, 1.0))[0].rmse < 1e-6


def test_without_domain_the_measurement_ends_are_used():
    norm = prepare(*_inner_poiseuille())[2]
    assert (norm.x0, norm.x1) == (0.1, 0.9)


@pytest.mark.parametrize("domain", [(0.2, 1.0), (0.0, 0.5), (1.0, 0.0), (0.0, np.inf)])
def test_invalid_domain_is_rejected(domain):
    with pytest.raises(ValueError):
        prepare(*_inner_poiseuille(), domain=domain)


@pytest.mark.parametrize("alpha", [0.3, 4.0])
def test_womersley_is_evaluated_as_pipe_flow(alpha):
    r = np.linspace(0.0, 1.0, 2001)
    u = get_case("womersley").evaluate(r, (1.0, alpha, 0.0))
    ev = evaluate(_fit("womersley", r, u), viscosity=1.0, n_samples=0)
    f = u * 2.0 * r
    mean = float(np.sum((f[1:] + f[:-1]) * np.diff(r)) / 2.0)
    assert ev.geometry == "pipe_axis"
    assert ev["mean_velocity"].value == pytest.approx(mean, rel=1e-3)
    assert ev["flow_rate"].unit == "m^3/s"
    assert ev["flow_rate"].value == pytest.approx(np.pi * mean, rel=1e-3)
    assert ev["wall_shear_stress_0"].value > 0
    if alpha < 1:  # quasi-steady limit: parabola with wall shear rate 2
        assert ev["wall_shear_rate_0"].value == pytest.approx(2.0, rel=1e-2)


@pytest.mark.parametrize("extra", [[], ["--nn"]])
def test_cli_domain(tmp_path, capsys, extra):
    path = tmp_path / "p.csv"
    np.savetxt(path, np.column_stack(_inner_poiseuille()), delimiter=",", header="x,u", comments="")
    args = [str(path), "--domain", "0", "1", "--evaluate", "--viscosity", "1", *extra]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert ("fitting all cases instead" in out) == bool(extra)
