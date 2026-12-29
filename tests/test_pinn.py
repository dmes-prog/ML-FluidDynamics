import numpy as np
import pytest

from mlfluiddynamics import simulate
from mlfluiddynamics.cases import get_case
from mlfluiddynamics.pinn import fit_pinn


def test_pinn_recovers_driving_term_of_poiseuille_flow():
    # u = a xi (1 - xi) -> -d²u/dx² = 2a / L².
    x, u, _ = simulate(get_case("poiseuille_plane"), (2.0,), n=40, noise=0.005, rng=0)
    result = fit_pinn(x, u)
    assert result.source == pytest.approx(4.0, rel=0.1)
    assert np.allclose(result.predict(x), u, atol=0.05)


def test_pinn_finds_zero_driving_term_for_couette_flow():
    x, u, _ = simulate(get_case("couette"), (1.0,), n=40, noise=0.005, rng=0)
    result = fit_pinn(x, u)
    assert abs(result.source) < 0.3


def test_pinn_scales_driving_term_with_physical_domain_length():
    x, u, _ = simulate(get_case("poiseuille_plane"), (2.0,), n=50, noise=0.0, rng=1, length=3.0)
    result = fit_pinn(x, u)
    assert result.source == pytest.approx(4.0 / 9.0, rel=1e-10)


def test_pinn_rejects_insufficiently_distinct_positions():
    with pytest.raises(ValueError, match="at least 5"):
        fit_pinn([0, 1, 2, 3], [0, 1, 1, 0])


def test_pinn_rejects_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        fit_pinn(np.linspace(0, 1, 10), np.linspace(0, 1, 10), backend="x")


def test_pinn_torch_backend_recovers_driving_term():
    pytest.importorskip("torch")
    x, u, _ = simulate(get_case("poiseuille_plane"), (2.0,), n=40, noise=0.005, rng=0)
    result = fit_pinn(x, u, backend="torch", epochs=1500)
    assert result.source == pytest.approx(4.0, rel=0.1)
    assert np.allclose(result.predict(x), u, atol=0.05)


def test_pinn_torch_backend_reports_missing_torch(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "torch":
            raise ImportError("no torch")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    x, u, _ = simulate(get_case("couette"), (1.0,), n=20, noise=0.0, rng=0)
    with pytest.raises(ImportError, match="PyTorch"):
        fit_pinn(x, u, backend="torch")
