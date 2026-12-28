import numpy as np
import pytest

from mlfluiddynamics import CASES, FlowNet, decide, rank_cases, save_csv, simulate, suggest_positions
from mlfluiddynamics.cli import main


@pytest.fixture(scope="module")
def net():
    return FlowNet.pretrained()


def clear_case():
    x, u, _ = simulate(CASES["hagen_poiseuille"], (1.0,), n=40, noise=0.005, rng=1, length=0.025)
    return x, u


# --- decide -------------------------------------------------------------------------------------

def test_clear_profile_is_decided(net):
    x, u = clear_case()
    d = net.decide(x, u)
    assert d.decided and d.best.case.name == "hagen_poiseuille"
    assert d.message.startswith("Decision: hagen_poiseuille")


def test_threshold_above_one_marks_everything_as_ambiguous(net):
    x, u = clear_case()
    d = net.decide(x, u, threshold=1.01)
    assert not d.decided
    assert d.message.startswith("NOT UNAMBIGUOUS")


def test_alternatives_are_listed_by_score(net):
    rng = np.random.default_rng(5)
    from mlfluiddynamics.nn import _sample_params

    for _ in range(400):  # find an uncertain profile: high noise, few points
        name = ["stokes_first", "stokes_second", "couette", "couette_poiseuille"][int(rng.integers(4))]
        x, u, _ = simulate(CASES[name], _sample_params(CASES[name], rng), n=24, noise=0.05, rng=rng, random_x=True)
        d = net.decide(x, u)
        if not d.decided and d.alternatives:
            assert d.alternatives[0] == d.ranking[1].case.name
            assert all(a in d.message for a in d.alternatives)
            return
    pytest.fail("no uncertain profile found")


def test_decide_falls_back_to_bic_weights_without_network():
    x, u = clear_case()
    d = decide(rank_cases(x, u))
    assert d.decided and d.best.case.name == "hagen_poiseuille"


def test_empty_ranking_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        decide([])


def test_flagging_uncertain_results_raises_the_accuracy_of_the_rest(net):
    from mlfluiddynamics.nn import _sample_params

    rng = np.random.default_rng(31)
    ok, decided = [], []
    for name, case in CASES.items():
        for _ in range(40):
            x, u, _ = simulate(case, _sample_params(case, rng), n=30, noise=0.05, rng=rng, random_x=True)
            d = net.decide(x, u, threshold=0.95)
            ok.append(d.best.case.name == name)
            decided.append(d.decided)
    ok, decided = np.array(ok), np.array(decided)
    assert decided.mean() > 0.8  # most results are still decided
    assert ok[decided].mean() > ok.mean() + 0.01


# --- restricting the candidates -----------------------------------------------------------------

def test_restricted_candidates_are_respected(net):
    x, u = clear_case()
    allowed = ["power_law", "couette"]
    assert {c.name for c in net.shortlist(x, u, k=3, cases=allowed)} == set(allowed)
    ranked = net.identify(x, u, k=3, cases=allowed)
    assert {r.case.name for r in ranked} <= set(allowed)
    assert sum(r.score for r in ranked) == pytest.approx(1.0)
    proba = net.predict_proba(x, u, cases=allowed)
    assert set(proba) == set(allowed) and sum(proba.values()) == pytest.approx(1.0)


def test_uniform_probabilities_when_network_gives_allowed_cases_no_mass(net):
    x, u = clear_case()  # network is sure it is a pipe flow
    proba = net.predict_proba(x, u, cases=["couette", "laplace_dirichlet"])
    assert proba == {"couette": pytest.approx(0.5), "laplace_dirichlet": pytest.approx(0.5)}


def test_unknown_candidate_name_is_reported(net):
    x, u = clear_case()
    with pytest.raises(KeyError, match="unknown flow case"):
        net.predict_proba(x, u, cases=["nonsense"])


# --- measurement suggestions ----------------------------------------------------------------------

def fits_of_two_cases():
    x, u, _ = simulate(CASES["couette_poiseuille"], (1.0, 2.0), n=40, noise=0.01, rng=2, length=0.01)
    ranking = {r.case.name: r for r in rank_cases(x, u, cases=[CASES["couette"], CASES["couette_poiseuille"]])}
    return x, ranking["couette_poiseuille"], ranking["couette"]


def test_suggestions_lie_in_the_domain_and_are_well_separated():
    x, a, b = fits_of_two_cases()
    s = suggest_positions(a, b, x=x, n=4, min_separation=0.1)
    assert len(s.positions) == 4
    assert all(x.min() - 1e-12 <= p <= x.max() + 1e-12 for p in s.positions)
    gaps = np.abs(np.subtract.outer(s.positions, s.positions))[np.triu_indices(4, 1)]
    assert gaps.min() >= 0.1 * (x.max() - x.min()) - 1e-12
    assert s.separation == sorted(s.separation, reverse=True)


def test_best_position_maximises_the_difference_between_the_fits():
    x, a, b = fits_of_two_cases()
    s = suggest_positions(a, b, x=x, n=3)
    grid = np.linspace(x.min(), x.max(), 5000)
    best = grid[np.argmax(np.abs(a.predict(grid) - b.predict(grid)))]
    assert s.positions[0] == pytest.approx(best, abs=2e-3 * (x.max() - x.min()))


def test_suggested_points_separate_more_than_random_points():
    x, a, b = fits_of_two_cases()
    s = suggest_positions(a, b, x=x, n=5)
    sigma = s.sigma
    rng = np.random.default_rng(0)
    random_gain = np.mean([np.sum(((a.predict(p) - b.predict(p)) / sigma) ** 2)
                           for p in (rng.uniform(x.min(), x.max(), 5) for _ in range(200))])
    assert sum(s.separation) > random_gain


def test_points_needed_and_current_separation():
    x, a, b = fits_of_two_cases()
    s = suggest_positions(a, b, x=x)
    expected = float(np.sum(((a.predict(x) - b.predict(x)) / s.sigma) ** 2))
    assert s.current_separation == pytest.approx(expected)
    if s.current_separation >= s.target:
        assert s.points_needed == 0
    else:
        assert s.points_needed == int(np.ceil((s.target - s.current_separation) / s.separation[0]))
    assert "add measurements near" in s.describe("m")


def test_identical_fits_cannot_be_separated():
    x, a, _ = fits_of_two_cases()
    s = suggest_positions(a, a, x=x)
    assert s.points_needed is None
    assert "too similar" in s.describe()


# --- command line -----------------------------------------------------------------------------------

def test_cli_cases_option_restricts_the_candidates(tmp_path, capsys):
    x, u = clear_case()
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--nn", "--cases", "power_law,couette", "--top", "5"]) == 0
    out = capsys.readouterr().out
    table = [ln.split()[1] for ln in out.splitlines() if ln.split() and ln.split()[0].isdigit()]
    assert table and set(table) <= {"power_law", "couette"}
    assert "hagen_poiseuille" not in out


def test_cli_reports_ambiguity_with_suggestion(tmp_path, capsys):
    x, u = clear_case()
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--nn", "--threshold", "1.01"]) == 0
    out = capsys.readouterr().out
    assert "NOT UNAMBIGUOUS" in out


def test_cli_decision_line_for_a_clear_profile(tmp_path, capsys):
    x, u = clear_case()
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--nn"]) == 0
    assert "Decision: hagen_poiseuille" in capsys.readouterr().out


def test_cli_unknown_case_is_an_error(tmp_path, capsys):
    x, u = clear_case()
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--cases", "nonsense"]) == 1
    assert "unknown flow case" in capsys.readouterr().err
