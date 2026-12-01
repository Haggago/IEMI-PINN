import argparse
import csv
import json

import numpy as np
import pytest

from iemi_pinn.field_to_line import (
    C0,
    WireOverGround,
    plane_wave_electric_field,
)
from iemi_pinn.radiated_pinn import (
    REFERENCE_IMPEDANCE_OHM,
    build_case_features,
)
from scripts.train_openems_radiated_pinn import (
    _default_metadata_path,
    _frequency_splits,
    _read_openems_profiles,
    _reference_status,
)


def test_openems_profile_loader_normalizes_and_removes_incident_potential(
    tmp_path,
):
    profile_path = tmp_path / "profiles.csv"
    metadata_path = tmp_path / "profiles.metadata.json"
    metadata_path.write_text(json.dumps({"solver": "openEMS"}))
    fields = (
        "theta_inc_deg",
        "phi_inc_deg",
        "polarization",
        "length_m",
        "height_m",
        "wire_radius_m",
        "zl_ohm",
        "zr_ohm",
        "position_m",
        "frequency_hz",
        "incident_e_re_v_s_per_m",
        "incident_e_im_v_s_per_m",
        "voltage_re_v_s",
        "voltage_im_v_s",
        "current_re_a_s",
        "current_im_a_s",
    )
    frequencies = np.linspace(300e6, 1.5e9, 5)
    positions = np.array([-0.25, 0.0, 0.25])
    line = WireOverGround(length_m=1.0, origin_x_m=-0.5, loss_model="lossless")
    theta, phi, eta = np.deg2rad([45.0, 0.0, 90.0])
    expected_target = np.tile([0.3, -0.2, 0.1, 0.05], (len(positions), 1))

    with profile_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for frequency in frequencies:
            position_norm = positions + 0.5
            features = build_case_features(
                position_norm, frequency, theta, phi, eta, line
            )
            phase = (
                features[:, 2]
                * 2.0
                * np.pi
                * frequency
                / C0
                * position_norm
            )
            external = (
                features[:, 5] + 1j * features[:, 6]
            ) * np.exp(-1j * phase)
            scattered = expected_target[:, 0] + 1j * expected_target[:, 1]
            current = expected_target[:, 2] + 1j * expected_target[:, 3]
            total_voltage = scattered + external
            field_factor = np.dot(
                plane_wave_electric_field(
                    frequency, [[0.0, 0.0, line.height_m]], theta, phi, eta
                )[0],
                [np.cos(theta), 0.0, np.sin(theta)],
            )
            incident = 2.0 - 0.5j
            for index, position in enumerate(positions):
                measured_voltage = (
                    total_voltage[index] * incident / field_factor
                )
                measured_current = (
                    current[index]
                    * line.length_m
                    / REFERENCE_IMPEDANCE_OHM
                    * incident
                    / field_factor
                )
                writer.writerow(
                    {
                        "theta_inc_deg": 45.0,
                        "phi_inc_deg": 0.0,
                        "polarization": "p",
                        "length_m": line.length_m,
                        "height_m": line.height_m,
                        "wire_radius_m": line.radius_m,
                        "zl_ohm": 50.0,
                        "zr_ohm": 50.0,
                        "position_m": position,
                        "frequency_hz": frequency,
                        "incident_e_re_v_s_per_m": incident.real,
                        "incident_e_im_v_s_per_m": incident.imag,
                        "voltage_re_v_s": measured_voltage.real,
                        "voltage_im_v_s": measured_voltage.imag,
                        "current_re_a_s": measured_current.real,
                        "current_im_a_s": measured_current.imag,
                    }
                )

    read_frequencies, read_positions, features, targets, metadata = (
        _read_openems_profiles(profile_path, metadata_path, "lossless")
    )
    np.testing.assert_allclose(read_frequencies, frequencies)
    np.testing.assert_allclose(read_positions, positions)
    np.testing.assert_allclose(
        targets, np.repeat(expected_target[None, :, :], 5, axis=0), rtol=2e-6
    )
    assert features.shape == (5, 3, 16)
    assert metadata["solver"] == "openEMS"


def test_frequency_splits_hold_out_whole_frequencies_and_keep_endpoints():
    training, validation, test = _frequency_splits(9)
    assert set(training).isdisjoint(validation)
    assert set(training).isdisjoint(test)
    assert set(validation).isdisjoint(test)
    assert 0 in training and 8 in training
    assert len(training) == 5
    assert len(validation) == 2
    assert len(test) == 2


def test_training_requires_passing_time_and_mesh_evidence(tmp_path):
    profile_path = tmp_path / "profiles.csv"
    time_path = tmp_path / "time.json"
    mesh_path = tmp_path / "mesh.json"
    passing_evidence = {
        "passes": True,
        "fine_profile": str(profile_path),
    }
    time_path.write_text(json.dumps(passing_evidence))
    mesh_path.write_text(json.dumps(passing_evidence))
    args = argparse.Namespace(
        profiles_csv=profile_path,
        time_evidence=time_path,
        mesh_evidence=mesh_path,
        allow_unconverged_reference=False,
    )
    status, evidence = _reference_status(args, {})
    assert status == "mesh_time_gates_passed"
    assert set(evidence) == {"time", "mesh"}

    mesh_path.write_text(
        json.dumps({"passes": False, "fine_profile": str(profile_path)})
    )
    with pytest.raises(ValueError, match="mesh convergence evidence"):
        _reference_status(args, {})

    args.time_evidence = None
    args.mesh_evidence = None
    with pytest.raises(ValueError, match="requires passing"):
        _reference_status(args, {})


def test_default_metadata_path_uses_paired_response_metadata(tmp_path):
    profile_path = tmp_path / "radiated-profile-lambda12-t40.csv"
    response_metadata = tmp_path / "radiated-response-lambda12-t40.metadata.json"
    response_metadata.touch()
    assert _default_metadata_path(profile_path) == response_metadata
