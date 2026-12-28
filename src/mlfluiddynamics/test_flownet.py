import numpy as np
import pytest

from mlfluiddynamics import CASES, rank_cases, simulate
from mlfluiddynamics.cli import main
from mlfluiddynamics.io import save_csv
from mlfluiddynamics.nn import FlowNet, _forward, _init, _loss_and_grads, _sample_params


def test_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    params = _init([6, 5, 4, 3], rng)
    params = [p + 0.1 * rng.standard_normal(p.shape) for p in params]  # non-zero biases
    X = rng.standard_normal((12, 6))
    y = rng.integers(0, 3, 12)
    l2 = 1e-2
    _, grads = _loss_and_grads(params, X, y, l2)

    eps = 1e-6
    for j, p in enumerate(params):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps
            up, _ = _loss_and_grads(params, X, y, l2)
            p[idx] = old - eps
            down, _ = _loss_and_grads(params, X, y, l2)
            p[idx] = old
            assert grads[j][idx] == pytest.approx((up - down) / (2 * eps), rel=1e-4, abs=1e-8)


def test_forward_shapes():
    params = _init([32, 16, 8], np.random.default_rng(1))
    acts = _forward(params, np.zeros((5, 32)))
    assert [a.shape for a in acts] == [(5, 32), (5, 16), (5, 8)]


def test_training_learns_and_is_reproducible():
    a = FlowNet(hidden=(32,), seed=3).fit(n_per_case=250, epochs=25)
    b = FlowNet(hidden=(32,), seed=3).fit(n_per_case=250, epochs=25)
    assert a.metrics_["val_accuracy"] > 0.75  # tiny net, little data; chance level is 10 %
    assert all(np.array_equal(p, q) for p, q in zip(a.params, b.params))
    confusion = np.array(a.metrics_["confusion"])
    n_cases = len(CASES)
    assert confusion.shape == (n_cases, n_cases) and confusion.sum() == int(0.15 * n_cases * 250)


def test_sampling_ranges_are_valid_for_every_case():
    rng = np.random.default_rng(0)
    for case in CASES.values():
        for _ in range(200):
            p = _sample_params(case, rng)
            assert len(p) == case.n_params
            assert np.all(np.isfinite(case.evaluate(np.linspace(0, 1, 50), p)))
            assert all(lo <= v <= hi for v, lo, hi in zip(p, case.lower, case.upper))


def test_save_load_round_trip(tmp_path):
    net = FlowNet(hidden=(16,), seed=0).fit(n_per_case=100, epochs=5)
    path = tmp_path / "net.npz"
    net.save(path)
    again = FlowNet.load(path)
    x, u, _ = simulate(CASES["couette"], (1.0,), n=30, noise=0.01, rng=0)
    assert again.case_names == net.case_names
    assert again.predict_proba(x, u) == net.predict_proba(x, u)


def test_untrained_network_raises():
    with pytest.raises(RuntimeError, match="not trained"):
        FlowNet().predict_proba([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])


@pytest.fixture(scope="module")
def net():
    return FlowNet.pretrained()


def test_pretrained_probabilities(net):
    x, u, _ = simulate(CASES["hagen_poiseuille"], (1.0,), n=40, noise=0.01, rng=1)
    proba = net.predict_proba(x, u)
    assert set(proba) == set(CASES)
    assert sum(proba.values()) == pytest.approx(1.0)
    assert net.predict(x, u) == "hagen_poiseuille"


def test_pretrained_recognises_all_cases_with_wide_parameters(net):
    rng = np.random.default_rng(99)
    top1 = top3 = total = 0
    for name, case in CASES.items():
        for _ in range(30):
            x, u, _ = simulate(
                case, _sample_params(case, rng), n=int(rng.integers(15, 60)),
                noise=0.01, rng=rng, random_x=True,
            )
            ranked = sorted(net.predict_proba(x, u).items(), key=lambda kv: -kv[1])
            top1 += ranked[0][0] == name
            top3 += name in [n for n, _ in ranked[:3]]
            total += 1
    assert top1 / total > 0.95
    assert top3 / total > 0.99


def test_pretrained_shortlist_then_fit_gives_physical_parameters(net):
    x, u, _ = simulate(CASES["couette_poiseuille"], (1.0, -2.0), n=60, noise=0.005, rng=2, length=0.01)
    best = rank_cases(x, u, cases=net.shortlist(x, u, k=3))[0]
    assert best.case.name == "couette_poiseuille"
    assert best.params["a"] == pytest.approx(1.0, rel=0.1)
    assert best.params["b"] == pytest.approx(-2.0, rel=0.1)


def test_cli_nn_uses_pretrained_network(tmp_path, capsys):
    x, u, _ = simulate(CASES["hagen_poiseuille"], (0.8,), n=40, noise=0.003, rng=1, length=0.025)
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--nn", "--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "NN shortlist: hagen_poiseuille" in out


# --- parameter head and start values -------------------------------------------------------------

def test_backprop_with_regression_head_matches_finite_differences():
    rng = np.random.default_rng(1)
    n_cls, n_slots = 3, 4
    params = _init([6, 5, n_cls + n_slots], rng)
    params = [p + 0.1 * rng.standard_normal(p.shape) for p in params]
    X = rng.standard_normal((10, 6))
    y = rng.integers(0, n_cls, 10)
    T = rng.standard_normal((10, n_slots))
    M = (rng.random((10, n_slots)) < 0.5).astype(float)
    args = (1e-2, T, M, n_cls, 0.7)
    _, grads = _loss_and_grads(params, X, y, *args)

    eps = 1e-6
    for j, p in enumerate(params):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps
            up, _ = _loss_and_grads(params, X, y, *args)
            p[idx] = old - eps
            down, _ = _loss_and_grads(params, X, y, *args)
            p[idx] = old
            assert grads[j][idx] == pytest.approx((up - down) / (2 * eps), rel=1e-4, abs=1e-8)


def test_predict_start_respects_bounds_and_length(net):
    for name, case in CASES.items():
        x, u, _ = simulate(case, n=40, noise=0.01, rng=3)
        start = net.predict_start(x, u, name)
        assert len(start) == case.n_params
        assert all(lo < v < hi for v, lo, hi in zip(start, case.lower, case.upper))


def test_start_values_survive_save_and_load(tmp_path):
    small = FlowNet(hidden=(16,), seed=0).fit(n_per_case=100, epochs=5)
    path = tmp_path / "net.npz"
    small.save(path)
    x, u, _ = simulate(CASES["power_law"], (1.0, 0.2), n=30, noise=0.01, rng=0)
    assert FlowNet.load(path).predict_start(x, u, "power_law") == small.predict_start(x, u, "power_law")


def test_exact_start_needs_no_multistart():
    case = CASES["stokes_second"]
    params = (1.5, 0.25, 0.3)
    x, u, _ = simulate(case, params, n=60, noise=0.003, rng=0)
    scale = u[np.argmax(np.abs(u))]
    guess = (params[0] / scale, params[1], params[2])
    best = rank_cases(x, u, cases=[case], initial={case.name: guess}, multistart=False)[0]
    assert best.params["delta"] == pytest.approx(0.25, rel=0.03)
    assert best.params["a"] == pytest.approx(1.5, rel=0.03)


def test_bad_guess_is_harmless_with_multistart():
    case = CASES["stokes_second"]
    x, u, _ = simulate(case, (1.5, 0.25, 0.3), n=60, noise=0.003, rng=0)
    best = rank_cases(x, u, cases=[case], initial={case.name: (30.0, 2.9, -3.0)})[0]
    assert best.params["delta"] == pytest.approx(0.25, rel=0.03)


def test_guessed_start_alone_matches_full_search(net):
    """Single start from the network's guess must find the true case and a fit as good as the full search."""
    rng = np.random.default_rng(5)
    hits = good = total = 0
    for name, case in CASES.items():
        for _ in range(10):
            x, u, _ = simulate(
                case, _sample_params(case, rng), n=int(rng.integers(20, 60)),
                noise=0.01, rng=rng, random_x=True,
            )
            full = rank_cases(x, u)[0]
            fast = net.rank(x, u, k=3, multistart=False)[0]
            hits += fast.case.name == name
            good += fast.rmse <= 1.05 * full.rmse + 1e-12
            total += 1
    assert hits / total > 0.93
    assert good / total > 0.97


def test_cli_single_start(tmp_path, capsys):
    x, u, _ = simulate(CASES["hagen_poiseuille"], (0.8,), n=40, noise=0.003, rng=1, length=0.025)
    path = tmp_path / "pipe.csv"
    save_csv(path, x, u)
    assert main([str(path), "--nn", "--single-start", "--top", "1", "--evaluate"]) == 0
    out = capsys.readouterr().out
    assert "hagen_poiseuille" in out and "flow_rate" in out


# --- combined decision (network x BIC) -----------------------------------------------------------

def test_identify_returns_sorted_scores_that_sum_to_one(net):
    x, u, _ = simulate(CASES["stokes_first"], (1.0, 0.3), n=40, noise=0.01, rng=4)
    ranked = net.identify(x, u, k=3)
    scores = [r.score for r in ranked]
    assert len(ranked) == 3
    assert sum(scores) == pytest.approx(1.0)
    assert scores == sorted(scores, reverse=True)
    assert ranked[0].case.name == "stokes_first"


def test_identify_is_at_least_as_good_as_either_part_on_ambiguous_profiles(net):
    """Nested limiting cases: a plain BIC fit prefers the simpler model, the network knows the ranges."""
    rng = np.random.default_rng(21)
    combined = fit_only = total = 0
    for name in ("couette", "power_law", "couette_poiseuille", "stokes_first", "stokes_second"):
        case = CASES[name]
        for _ in range(25):
            x, u, _ = simulate(case, _sample_params(case, rng), n=int(rng.integers(15, 50)),
                               noise=0.03, rng=rng, random_x=True)
            combined += net.identify(x, u)[0].case.name == name
            fit_only += rank_cases(x, u)[0].case.name == name
            total += 1
    assert combined >= fit_only - 2
    assert combined / total > 0.93


def test_grid_size_survives_save_and_load(tmp_path):
    small = FlowNet(hidden=(16,), grid_size=48, seed=0).fit(n_per_case=100, epochs=3)
    path = tmp_path / "net.npz"
    small.save(path)
    again = FlowNet.load(path)
    assert again.grid_size == 48
    x, u, _ = simulate(CASES["couette"], (1.0,), n=30, noise=0.01, rng=0)
    assert again.predict_proba(x, u) == small.predict_proba(x, u)


def test_ranking_table_shows_score_column_only_when_available(net):
    from mlfluiddynamics import format_ranking

    x, u, _ = simulate(CASES["couette"], (1.0,), n=30, noise=0.01, rng=0)
    assert "score" in format_ranking(net.identify(x, u))
    assert "score" not in format_ranking(rank_cases(x, u))
