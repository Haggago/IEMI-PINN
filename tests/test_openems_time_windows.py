import csv

import pytest

from scripts.compare_openems_time_windows import (
    _compare_rows,
    _read_complex_rows,
)


def test_profile_response_is_normalized_by_complex_incident_field(tmp_path):
    path = tmp_path / "profile.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "frequency_hz",
                "position_m",
                "voltage_re_v_s",
                "voltage_im_v_s",
                "incident_e_re_v_s_per_m",
                "incident_e_im_v_s_per_m",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "frequency_hz": "900000000",
                "position_m": "0.1",
                "voltage_re_v_s": "3",
                "voltage_im_v_s": "1",
                "incident_e_re_v_s_per_m": "1",
                "incident_e_im_v_s_per_m": "1",
            }
        )

    response = _read_complex_rows(
        path,
        ("frequency_hz", "position_m"),
        ("voltage_re_v_s", "voltage_im_v_s"),
        ("incident_e_re_v_s_per_m", "incident_e_im_v_s_per_m"),
    )
    assert response[("900000000", "0.1")] == pytest.approx(2.0 - 1.0j)


def test_window_comparison_checks_threshold_and_grid():
    coarse = {("left", "300000000"): 1.0 + 1.0j}
    within_threshold = {("left", "300000000"): 1.02 + 1.0j}
    assert _compare_rows(coarse, within_threshold, 0.05)[
        "passes_threshold"
    ]

    different_grid = {("left", "450000000"): 1.0 + 1.0j}
    with pytest.raises(ValueError, match="response grids differ"):
        _compare_rows(coarse, different_grid, 0.05)
