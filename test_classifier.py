import pytest

pytest.importorskip("sklearn")

from mlfluiddynamics import CASES, rank_cases, simulate  # noqa: E402
from mlfluiddynamics.classifier import ProfileClassifier  # noqa: E402


@pytest.fixture(scope="module")
def clf():
    return ProfileClassifier(seed=0).fit(n_per_case=250)


def test_holdout_accuracy_is_reasonable(clf):
    assert clf.holdout_accuracy_ > 0.8


def test_probabilities_sum_to_one(clf):
    x, u, _ = simulate(CASES["hagen_poiseuille"], (1.0,), n=40, noise=0.01, rng=1)
    proba = clf.predict_proba(x, u)
    assert set(proba) == set(CASES)
    assert sum(proba.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["couette", "hagen_poiseuille", "poiseuille_plane", "laplace_dirichlet"])
def test_shortlist_contains_true_case(clf, name):
    x, u, _ = simulate(CASES[name], n=50, noise=0.01, rng=11)
    assert name in [c.name for c in clf.shortlist(x, u, k=3)]


def test_hybrid_pipeline_gives_physical_parameters(clf):
    x, u, params = simulate(CASES["couette_poiseuille"], (1.0, 2.0), n=60, noise=0.005, rng=2)
    best = rank_cases(x, u, cases=clf.shortlist(x, u, k=3))[0]
    assert best.case.name == "couette_poiseuille"
    assert best.params["b"] == pytest.approx(2.0, rel=0.1)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        ProfileClassifier().predict_proba([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
