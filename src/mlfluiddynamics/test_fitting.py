import numpy as np
import pytest

from mlfluiddynamics import CASES, identify, prepare, rank_cases, simulate

# parameters chosen inside the realistic range of each case
PARAMS = {
    "couette": (1.4,),
    "poiseuille_plane": (2.0,),
    "couette_poiseuille": (1.0, 2.5),
    "hagen_poiseuille": (1.6,),
    "stokes_first": (1.2, 0.25),
    "stokes_second": (1.5, 0.25, 0.3),
    "laplace_dirichlet": (1.3,),
    "blasius": (1.4, 0.55),
    "womersley": (2.0, 6.0, 0.3),
    "power_law": (1.1, 1 / 7),
}


def test_every_case_has_a_test_parameter_set():
    assert set(PARAMS) == set(CASES)


@pytest.mark.parametrize("name", sorted(PARAMS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_correct_case_is_ranked_first_with_noise(name, seed):
    case = CASES[name]
    x, u, _ = simulate(case, PARAMS[name], n=60, noise=0.005, rng=seed)
    best = identify(x, u)
    assert best.case.name == name
    assert best.r2 > 0.99


@pytest.mark.parametrize("name", sorted(PARAMS))
def test_parameters_are_recovered_from_clean_data(name):
    case = CASES[name]
    x, u, _ = simulate(case, PARAMS[name], n=80)
    res = [r for r in rank_cases(x, u) if r.case.name == name][0]
    fitted = [res.params[k] for k in case.param_names]
    assert np.allclose(fitted, PARAMS[name], rtol=1e-3, atol=1e-3)


def test_physical_units_are_restored():
    case = CASES["hagen_poiseuille"]
    # pipe of radius 25 mm, peak velocity 0.8 m/s
    x, u, _ = simulate(case, (0.8,), n=40, noise=0.003, rng=3, length=0.025)
    best = identify(x, u)
    assert best.case.name == "hagen_poiseuille"
    assert best.params["a"] == pytest.approx(0.8, rel=0.02)
    assert best.rmse < 0.01
    assert np.allclose(best.predict(x), u, atol=0.02)


def test_reversed_flow_direction_gives_negative_amplitude():
    case = CASES["poiseuille_plane"]
    x, u, _ = simulate(case, (2.0,), n=40, noise=0.003, rng=4)
    best = identify(x, -u)
    assert best.case.name == "poiseuille_plane"
    assert best.params["a"] == pytest.approx(-2.0, rel=0.03)


def test_unsorted_input_is_handled():
    case = CASES["couette"]
    x, u, _ = simulate(case, (1.0,), n=30, noise=0.002, rng=5)
    perm = np.random.default_rng(0).permutation(x.size)
    assert identify(x[perm], u[perm]).case.name == "couette"


def test_weights_form_a_distribution_and_are_sorted():
    x, u, _ = simulate(CASES["power_law"], (1.0, 0.2), n=50, noise=0.01, rng=6)
    ranking = rank_cases(x, u)
    weights = [r.weight for r in ranking]
    assert sum(weights) == pytest.approx(1.0)
    assert weights == sorted(weights, reverse=True)
    assert [r.bic for r in ranking] == sorted(r.bic for r in ranking)


def test_extra_parameters_are_penalised_for_nested_models():
    # data are exactly plane Poiseuille; Couette-Poiseuille contains it as b-only case
    x, u, _ = simulate(CASES["poiseuille_plane"], (2.0,), n=50, noise=0.004, rng=7)
    assert identify(x, u).case.name == "poiseuille_plane"


def test_restricting_the_candidate_list():
    x, u, _ = simulate(CASES["couette"], (1.0,), n=30, noise=0.002, rng=8)
    only = rank_cases(x, u, cases=[CASES["couette"], CASES["hagen_poiseuille"]])
    assert [r.case.name for r in only][0] == "couette"
    assert len(only) == 2


@pytest.mark.parametrize(
    "x,u,message",
    [
        ([0, 1, 2], [0, 1, 2], "at least 5"),
        ([0, 1, 2, 3, 4], [0, 1, 2], "same length"),
        ([0, 1, 2, np.nan, 4], [0, 1, 2, 3, 4], "NaN"),
        ([1, 1, 1, 1, 1], [0, 1, 2, 3, 4], "non-zero range"),
        ([0, 1, 2, 3, 4], [0, 0, 0, 0, 0], "all velocities are zero"),
    ],
)
def test_invalid_input_is_rejected(x, u, message):
    with pytest.raises(ValueError, match=message):
        prepare(x, u)
