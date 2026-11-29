import numpy as np
import pytest

from scripts.generate_openems_dataset import _profile_probe_positions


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
