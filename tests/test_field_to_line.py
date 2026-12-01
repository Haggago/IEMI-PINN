import numpy as np
import pytest

from iemi_pinn.field_to_line import (
    C0,
    WireOverGround,
    line_parameters,
    plane_wave_electric_field,
    plane_wave_source_coefficients,
    solve_profile_ivp,
    transfer_spectrum,
)


def test_plane_wave_coefficients_match_direct_reflected_field():
    model = WireOverGround(orientation_rad=0.3)
    frequency = 850e6
    theta, phi, eta = np.deg2rad([37.0, 62.0, 41.0])
    source, external_voltage, longitudinal_number = (
        plane_wave_source_coefficients(
            frequency, theta, phi, eta, model
        )
    )

    wire_axis = np.array(
        [np.cos(model.orientation_rad), np.sin(model.orientation_rad), 0.0]
    )
    line_coordinates = np.linspace(0.0, model.length_m, 21)
    positions = (
        line_coordinates[:, None] * wire_axis
        + np.array([0.0, 0.0, model.height_m])
    )
    field = plane_wave_electric_field(
        frequency, positions, theta, phi, eta
    )
    expected_source = np.dot(field[0], wire_axis)
    assert np.asarray(source).item() == pytest.approx(expected_source)

    vertical_positions = np.column_stack(
        (
            np.zeros(101),
            np.zeros(101),
            np.linspace(0.0, model.height_m, 101),
        )
    )
    vertical_field = plane_wave_electric_field(
        frequency, vertical_positions, theta, phi, eta
    )
    expected_voltage = -np.trapezoid(
        vertical_field[:, 2], vertical_positions[:, 2]
    )
    assert np.asarray(external_voltage).item() == pytest.approx(
        expected_voltage.real, abs=1e-8
    )
    relative_phi = phi - model.orientation_rad
    expected_kx = (
        2.0
        * np.pi
        * frequency
        / C0
        * np.sin(theta)
        * np.cos(relative_phi)
    )
    assert np.asarray(longitudinal_number).item() == pytest.approx(expected_kx)


def test_non_coupled_polarization_has_zero_transfer():
    model = WireOverGround()
    response = transfer_spectrum(
        [500e6, 1e9],
        [0.0],
        [0.0],
        [0.0],
        model,
    )
    assert response.shape == (1, 2)
    np.testing.assert_array_equal(response, np.zeros_like(response))


def test_pec_reflection_cancels_tangential_ground_field():
    positions = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.0]])
    field = plane_wave_electric_field(
        1.1e9,
        positions,
        np.deg2rad(63.0),
        np.deg2rad(127.0),
        np.deg2rad(38.0),
    )
    np.testing.assert_allclose(field[:, :2], 0.0, atol=1e-14)


@pytest.mark.parametrize(
    ("loss_model", "angles"),
    [
        ("copper", (np.deg2rad(45.0), np.deg2rad(30.0), np.deg2rad(90.0))),
        ("copper", (np.deg2rad(89.5), 0.0, np.deg2rad(90.0))),
        ("lossless", (np.deg2rad(40.0), np.deg2rad(70.0), np.deg2rad(25.0))),
    ],
)
def test_closed_form_transfer_matches_independent_ivp(
    loss_model, angles
):
    model = WireOverGround(loss_model=loss_model)
    frequency = 720e6
    theta, phi, eta = angles
    analytic = transfer_spectrum(
        [frequency], [theta], [phi], [eta], model
    )[0, 0]
    voltage, _ = solve_profile_ivp(
        frequency,
        theta,
        phi,
        eta,
        [0.0],
        model,
    )
    assert analytic == pytest.approx(voltage[0], rel=2e-8, abs=1e-10)


def test_translating_line_origin_changes_only_plane_wave_phase():
    frequency = 850e6
    theta, phi, eta = np.deg2rad([45.0, 0.0, 90.0])
    centered = WireOverGround(loss_model="lossless")
    shifted = WireOverGround(
        length_m=centered.length_m,
        height_m=centered.height_m,
        radius_m=centered.radius_m,
        left_load_ohm=centered.left_load_ohm,
        right_load_ohm=centered.right_load_ohm,
        loss_model="lossless",
        origin_x_m=-centered.length_m / 2.0,
    )
    centered_transfer = transfer_spectrum(
        [frequency], [theta], [phi], [eta], centered
    )[0, 0]
    shifted_transfer = transfer_spectrum(
        [frequency], [theta], [phi], [eta], shifted
    )[0, 0]
    _, _, longitudinal_wave_number = plane_wave_source_coefficients(
        frequency, theta, phi, eta, centered
    )
    expected_phase = np.exp(
        1j
        * float(np.asarray(longitudinal_wave_number).item())
        * centered.length_m
        / 2.0
    )
    assert shifted_transfer == pytest.approx(
        centered_transfer * expected_phase, rel=1e-12
    )

    positions = np.array([0.0, centered.length_m / 2.0, centered.length_m])
    centered_profile = solve_profile_ivp(
        frequency, theta, phi, eta, positions, centered
    )
    shifted_profile = solve_profile_ivp(
        frequency, theta, phi, eta, positions, shifted
    )
    np.testing.assert_allclose(
        shifted_profile[0],
        centered_profile[0] * expected_phase,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        shifted_profile[1],
        centered_profile[1] * expected_phase,
        rtol=1e-12,
    )


def test_line_parameters_use_expected_air_tem_values():
    model = WireOverGround(loss_model="lossless")
    resistance, inductance, conductance, capacitance = line_parameters(
        500e6, model
    )
    assert resistance.item() == 0.0
    assert conductance.item() == 0.0
    assert inductance.item() > 0.0
    assert capacitance.item() > 0.0
    assert (inductance * capacitance).item() == pytest.approx(1.0 / C0**2)


def test_physical_load_voltage_satisfies_both_terminal_conditions():
    model = WireOverGround()
    voltage, current = solve_profile_ivp(
        930e6,
        np.deg2rad(53.0),
        np.deg2rad(17.0),
        np.deg2rad(82.0),
        [0.0, model.length_m],
        model,
    )
    assert voltage[0] == pytest.approx(
        -model.left_load_ohm * current[0], rel=1e-8, abs=1e-10
    )
    assert voltage[1] == pytest.approx(
        model.right_load_ohm * current[1], rel=1e-8, abs=1e-10
    )


def test_complex_load_impedances_satisfy_terminal_conditions():
    model = WireOverGround(
        left_load_ohm=50.0 + 12.0j,
        right_load_ohm=75.0 - 8.0j,
    )
    voltage, current = solve_profile_ivp(
        930e6,
        np.deg2rad(53.0),
        np.deg2rad(17.0),
        np.deg2rad(82.0),
        [0.0, model.length_m],
        model,
    )
    assert voltage[0] == pytest.approx(
        -model.left_load_ohm * current[0], rel=1e-8, abs=1e-10
    )
    assert voltage[1] == pytest.approx(
        model.right_load_ohm * current[1], rel=1e-8, abs=1e-10
    )


def test_short_circuit_load_is_supported():
    model = WireOverGround(left_load_ohm=0.0)
    voltage, _ = solve_profile_ivp(
        930e6,
        np.deg2rad(53.0),
        np.deg2rad(17.0),
        np.deg2rad(82.0),
        [0.0],
        model,
    )
    assert voltage[0] == pytest.approx(0.0, abs=1e-10)
