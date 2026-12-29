import pytest

from examples.benchmark_matrix import wilson_interval


def test_wilson_interval_contains_observed_proportion():
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high
    assert low == pytest.approx(0.4038, abs=0.001)
    assert high == pytest.approx(0.5962, abs=0.001)


def test_wilson_interval_handles_all_successes_without_degenerate_bounds():
    low, high = wilson_interval(20, 20)
    assert 0.0 < low < 1.0
    assert high == 1.0


def test_wilson_interval_rejects_empty_sample():
    with pytest.raises(ValueError, match="positive"):
        wilson_interval(0, 0)


def test_default_matrix_uses_fixed_eight_case_set():
    from examples.benchmark_matrix import CHECKED_IN_MATRIX_CASES, run_benchmark

    rows, summaries = run_benchmark(
        trials=1, noise_levels=[0.0], points=8, seed=7
    )
    assert len(CHECKED_IN_MATRIX_CASES) == 8
    assert len(rows) == 8
    assert {row["true_case"] for row in rows} == set(CHECKED_IN_MATRIX_CASES)
    assert summaries[-1]["trials"] == 8


def test_benchmark_rejects_empty_or_duplicate_case_selection():
    from examples.benchmark_matrix import run_benchmark

    with pytest.raises(ValueError, match="at least one case"):
        run_benchmark(trials=1, noise_levels=[0.0], points=8, seed=7, case_names=())
    with pytest.raises(ValueError, match="unique"):
        run_benchmark(
            trials=1, noise_levels=[0.0], points=8, seed=7,
            case_names=("couette", "couette")
        )
