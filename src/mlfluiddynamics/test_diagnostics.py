import numpy as np
import pytest

from mlfluiddynamics import diagnose, get_case, simulate, fit_case, prepare


def fitted():
    case = get_case("poiseuille_plane")
    x, u, _ = simulate(case, params=(1.0,), n=41, noise=0.0, rng=3)
    xi, uh, norm = prepare(x, u)
    return x, u, fit_case(case, xi, uh, norm)


def test_diagnostics_detect_clean_fit():
    x, u, result = fitted()
    d = diagnose(result, x, u, noise_std=0.01)
    assert d.rmse < 1e-6
    assert d.n == len(x)
    assert d.standardized_max_abs is not None


def test_diagnostics_flag_systematic_mismatch():
    x, u, result = fitted()
    distorted = u + 0.08 * np.sin(8 * np.pi * x)
    d = diagnose(result, x, distorted, noise_std=0.005)
    assert d.rmse > 0.01
    assert d.warnings


@pytest.mark.parametrize("kwargs", [
    {"noise_std": 0.0}, {"noise_std": -1.0}, {"noise_std": np.nan}
])
def test_invalid_noise_scale(kwargs):
    x, u, result = fitted()
    with pytest.raises(ValueError):
        diagnose(result, x, u, **kwargs)


def test_duplicate_positions_rejected():
    x, u, result = fitted()
    x[1] = x[0]
    with pytest.raises(ValueError):
        diagnose(result, x, u)
