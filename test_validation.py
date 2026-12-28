import numpy as np
import pytest

from mlfluiddynamics.validation import validate_measurements


def test_clean_profile_passes():
    report = validate_measurements([0, 0.5, 1], [0, 1, 0])
    assert report.ok
    assert report.warnings == ()


def test_duplicate_positions_are_flagged():
    report = validate_measurements([0, 0.5, 0.5, 1], [0, 1, 1, 0])
    assert not report.ok
    assert any("duplicate" in item for item in report.warnings)


def test_unsorted_positions_are_flagged_without_reordering():
    report = validate_measurements([1, 0, 0.4, 0.7], [0, 0, 0.8, 0.4])
    assert report.ok
    assert not report.monotonic_positions


def test_invalid_shapes_and_nonfinite_values_rejected():
    with pytest.raises(ValueError, match="equal lengths"):
        validate_measurements([0, 1, 2], [0, 1])
    with pytest.raises(ValueError, match="at least 3"):
        validate_measurements([0, 1], [0, 1])
    with pytest.raises(ValueError, match="finite"):
        validate_measurements([0, 0.5, 1], [0, np.nan, 0])


def test_spike_is_flagged_but_wide_smooth_profile_is_not():
    s = np.linspace(0, 1, 40)
    smooth = 20.0 * s**0.14
    assert not any("outlier" in w for w in validate_measurements(s, smooth).warnings)
    spiky = 4 * s * (1 - s)
    spiky[20] += 0.5
    assert any("outlier" in w for w in validate_measurements(s, spiky).warnings)
