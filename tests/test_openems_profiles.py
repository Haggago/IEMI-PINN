import numpy as np
import pytest

from scripts.generate_openems_dataset import (
    _paired_time_limit_ns,
    _profile_probe_positions,
)


def test_paired_time_limit_uses_reference_end_time():
    assert _paired_time_limit_ns(None, 12.5e-9) == pytest.approx(12.5)
    assert _paired_time_limit_ns(15.0, 12.5e-9) == 15.0


@pytest.mark.parametrize("reference_end_time_s", (0.0, float("nan"), float("inf")))
def test_paired_time_limit_rejects_invalid_reference_duration(
    reference_end_time_s,
):
    with pytest.raises(ValueError):
        _paired_time_limit_ns(None, reference_end_time_s)


def test_profile_probe_positions_are_interior_and_uniform():
    positions = _profile_probe_positions(1.0, 4)
    assert np.allclose(positions, [-0.3, -0.1, 0.1, 0.3])
    assert np.all(np.diff(positions) > 0.0)
    assert positions[0] > -0.5
    assert positions[-1] < 0.5


@pytest.mark.parametrize(
    ("length_m", "point_count"),
    ((0.0, 4), (float("nan"), 4), (1.0, 1)),
)
def test_profile_probe_positions_reject_invalid_geometry(length_m, point_count):
    with pytest.raises(ValueError):
        _profile_probe_positions(length_m, point_count)
