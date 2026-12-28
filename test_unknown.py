import numpy as np
import pytest

from mlfluiddynamics import detect_unknown, list_cases, rank_cases, simulate
from mlfluiddynamics.cli import main
from mlfluiddynamics.unknown import Verdict


def _report(x, u, **kw):
    return detect_unknown(rank_cases(x, u), x, u, **kw)


def test_library_data_is_known_at_moderate_noise():
    rng = np.random.default_rng(1)
    flagged = 0
    total = 0
    for case in list_cases():
        for _ in range(5):
            x, u, _ = simulate(case, n=40, noise=0.02, rng=rng)
            flagged += _report(x, u).verdict is not Verdict.KNOWN
            total += 1
    assert flagged / total <= 0.05


@pytest.mark.parametrize(
    "profile",
    [
        lambda s: np.exp(-(((s - 0.5) / 0.18) ** 2)),  # jet / wake
        lambda s: 0.35 + 0.65 * s,  # wall slip
        lambda s: 1 - np.exp(-6 * s),  # suction layer
    ],
)
def test_out_of_library_profiles_are_flagged_unknown(profile):
    rng = np.random.default_rng(2)
    s = np.linspace(0, 1, 40)
    u = profile(s) + rng.normal(0, 0.01, s.size)
    rep = _report(s, u)
    assert rep.is_unknown
    assert "UNKNOWN FLOW" in rep.message
    assert len(rep.candidates) == len(list_cases())


def test_small_systematic_error_is_only_approximate():
    s = np.linspace(0, 1, 60)
    u = 4 * s * (1 - s) + 0.004 * np.sin(6 * np.pi * s)
    u = u + np.random.default_rng(3).normal(0, 0.0005, s.size)
    rep = _report(s, u)
    assert rep.verdict is Verdict.APPROXIMATE


def test_too_few_points_cannot_be_assessed():
    x, u, _ = simulate(list_cases()[0], n=10, noise=0.0, rng=0)
    rep = detect_unknown(rank_cases(x, u), x, u)
    assert rep.verdict is Verdict.INSUFFICIENT_DATA
    assert "cannot be assessed" in rep.message


def test_chi_square_uses_independent_noise_level():
    x, u, _ = simulate(list_cases()[1], n=40, noise=0.0, rng=0)
    u = u + np.random.default_rng(5).normal(0, 0.05 * np.max(np.abs(u)), u.size)
    ranked = rank_cases(x, u)
    ok = detect_unknown(ranked, x, u, noise_std=0.05 * np.max(np.abs(u)))
    assert ok.candidates[0].p_chi2 is not None
    # claiming a much smaller noise level makes even the correct model implausible
    bad = detect_unknown(ranked, x, u, noise_std=0.005 * np.max(np.abs(u)))
    assert bad.verdict is not Verdict.KNOWN


def test_invalid_arguments():
    x, u, _ = simulate(list_cases()[0], n=30, noise=0.01, rng=0)
    ranked = rank_cases(x, u)
    with pytest.raises(ValueError):
        detect_unknown([], x, u)
    with pytest.raises(ValueError):
        detect_unknown(ranked, x, u, alpha=1.5)
    with pytest.raises(ValueError):
        detect_unknown(ranked, x, u, noise_std=-1.0)
    with pytest.raises(ValueError):
        detect_unknown(ranked, x, u, tolerance=-0.1)


def test_cli_reports_unknown_flow(tmp_path, capsys):
    s = np.linspace(0, 1, 40)
    u = np.exp(-(((s - 0.5) / 0.18) ** 2)) + np.random.default_rng(4).normal(0, 0.01, s.size)
    f = tmp_path / "jet.csv"
    f.write_text("\n".join(f"{a},{b}" for a, b in zip(s, u)))
    assert main([str(f)]) == 0
    out = capsys.readouterr().out
    assert "UNKNOWN FLOW" in out
    assert "Input quality" in out


def test_mixing_length_turbulence_is_only_approximately_a_power_law():
    # independent solver: a power law is a known approximation of the turbulent mean profile
    from test_numerical_validation import interp_samples, mixing_length_channel

    y, u = mixing_length_channel(5000)
    x, uu = interp_samples(y, u, 40, 0.005, 1, 1.0)
    rep = _report(x, uu)
    assert rep.verdict is Verdict.APPROXIMATE
    assert rep.best == "power_law"
