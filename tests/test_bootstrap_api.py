import numpy as np
import pytest

from mlfluiddynamics import rank_cases
from mlfluiddynamics.cases import get_case
from mlfluiddynamics.cli import main
from mlfluiddynamics.statistical_calibration import (
    detect_unknown_bootstrap,
    format_sensitivity,
    parametric_bootstrap,
    rho_sensitivity,
)
from mlfluiddynamics.unknown import Verdict

X = np.linspace(0.0, 1.0, 30)
CASES = [get_case("poiseuille_plane"), get_case("couette_poiseuille")]


def _data(bump=0.0, seed=1):
    clean = get_case("poiseuille_plane").evaluate(X, (1.0,)) + bump * np.sin(3 * np.pi * X)
    return clean + 0.01 * np.random.default_rng(seed).standard_normal(X.size)


def test_known_profile_is_kept_and_p_values_match_single_bootstrap():
    u = _data()
    ranked = rank_cases(X, u, CASES)
    report = detect_unknown_bootstrap(ranked, X, u, n_boot=99)
    assert report.verdict is Verdict.KNOWN
    single = parametric_bootstrap(X, u, ranked[0].case, n_boot=99, alpha=0.01)
    assert report.candidates[0].p_value == single.p_value
    assert "rho = 0" in report.message


def test_misfit_is_unknown():
    u = _data(bump=0.3)
    report = detect_unknown_bootstrap(rank_cases(X, u, CASES), X, u, n_boot=99)
    assert report.verdict is Verdict.UNKNOWN
    assert all(c.rejected for c in report.candidates)
    assert "p(boot)" in report.table()


def test_few_points_and_invalid_rho():
    x = X[:10]
    u = get_case("poiseuille_plane").evaluate(x, (1.0,))
    ranked = rank_cases(x, u, CASES)
    assert detect_unknown_bootstrap(ranked, x, u).verdict is Verdict.INSUFFICIENT_DATA
    with pytest.raises(ValueError):
        rho_sensitivity(ranked, x, u, rhos=(0.0, 1.0))


def test_sensitivity_states_whether_verdict_depends_on_rho():
    u = _data()
    reports = rho_sensitivity(rank_cases(X, u, CASES), X, u, rhos=(0.0, 0.3), n_boot=99)
    assert [r.rho for r in reports] == [0.0, 0.3]
    assert "same for all" in format_sensitivity(reports)


def test_cli(tmp_path, capsys):
    path = tmp_path / "data.csv"
    np.savetxt(path, np.column_stack([X, _data()]), delimiter=",")
    args = [str(path), "--cases", "poiseuille_plane,couette_poiseuille"]
    assert main(args + ["--bootstrap", "--rho", "0.3", "--n-boot", "99"]) == 0
    assert "Bootstrap adequacy (assumed rho = 0.3" in capsys.readouterr().out
    assert main(args + ["--rho", "0.3"]) == 2
    assert main(args + ["--bootstrap", "--n-boot", "20"]) == 2
    assert main(args + ["--bootstrap", "--rho", "1.0"]) == 2
