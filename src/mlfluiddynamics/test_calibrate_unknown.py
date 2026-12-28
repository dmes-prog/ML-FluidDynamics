import numpy as np
import pytest

from mlfluiddynamics import get_case, rank_cases
from mlfluiddynamics.cli import main
from mlfluiddynamics.statistical_calibration import (
    ar1_noise,
    calibration_report,
    detect_residual_correlation,
    parametric_bootstrap,
    wilson_interval,
)

X = np.linspace(0.0, 1.0, 40)
CASE = "poiseuille_plane"


def _data(rho, seed, n=40):
    x = np.linspace(0.0, 1.0, n)
    u = 4 * x * (1 - x) + 0.02 * ar1_noise(np.random.default_rng(seed), n, rho)
    return x, u


def test_ar1_noise_has_the_requested_correlation():
    e = ar1_noise(np.random.default_rng(0), 20000, 0.6)
    assert abs(np.corrcoef(e[:-1], e[1:])[0, 1] - 0.6) < 0.03
    assert abs(e.std() - 1.0) < 0.03
    with pytest.raises(ValueError):
        ar1_noise(np.random.default_rng(0), 10, 1.0)


def test_wilson_interval():
    low, high = wilson_interval(5, 100)
    assert 0.02 < low < 0.05 < high < 0.12
    with pytest.raises(ValueError):
        wilson_interval(2, 1)


@pytest.mark.parametrize("rho, low, high", [(0.0, 0.0, 0.12), (0.7, 0.85, 1.0)])
def test_correlation_flag_rate(rho, low, high):
    flags = []
    for seed in range(100):
        x, u = _data(rho, seed)
        fit = rank_cases(x, u, cases=[get_case(CASE)])[0]
        flags.append(detect_residual_correlation(fit, x, u, n_sim=499).correlated)
    assert low <= np.mean(flags) <= high


def test_bootstrap_with_known_rho_removes_false_alarms():
    results = [parametric_bootstrap(*_data(0.6, seed), CASE, rho=0.6, n_boot=39, seed=seed)
               for seed in range(30)]
    assert np.mean([r.p_classic < 0.05 for r in results]) > 0.5
    assert np.mean([r.rejected for r in results]) < 0.2


def test_bootstrap_rejects_a_wrong_model():
    x, u = _data(0.0, 1)
    u = u + 0.3 * np.exp(-((x - 0.7) / 0.08) ** 2)
    assert parametric_bootstrap(x, u, CASE, n_boot=39).rejected


@pytest.mark.parametrize("kwargs", [{"n_boot": 5}, {"alpha": 0.0}, {"rho": 1.0}])
def test_bootstrap_invalid_input(kwargs):
    with pytest.raises(ValueError):
        parametric_bootstrap(*_data(0.0, 0), CASE, **kwargs)


def test_report_table():
    report = calibration_report({CASE: (1.0,)}, outside={"line": lambda s: s}, points=(20,),
                                rhos=(0.0,), trials=3, n_boot=19)
    assert len(report.rows) == 5
    assert "correlation flag" in report.table()


def test_cli_states_the_noise_assumption(tmp_path, capsys):
    x = np.linspace(0.0, 1.0, 20)
    path = tmp_path / "p.csv"
    np.savetxt(path, np.column_stack([x, x * (1 - x)]), delimiter=",", header="x,u", comments="")
    assert main([str(path)]) == 0
    assert "assumes independent noise" in capsys.readouterr().out
