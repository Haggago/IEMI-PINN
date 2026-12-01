"""Agrawal field-to-line model for a wire above an ideal ground plane."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

C0 = 299_792_458.0
MU0 = 4.0e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0**2)


@dataclass(frozen=True)
class WireOverGround:
    """Canonical horizontal wire above an infinite PEC ground plane."""

    length_m: float = 1.0
    height_m: float = 0.01
    radius_m: float = 0.001
    left_load_ohm: complex = 50.0
    right_load_ohm: complex = 50.0
    orientation_rad: float = 0.0
    origin_x_m: float = 0.0
    loss_model: str = "copper"
    copper_conductivity_s_m: float = 5.8e7

    def __post_init__(self) -> None:
        positive = (
            self.length_m,
            self.height_m,
            self.radius_m,
        )
        if not np.all(np.isfinite(positive)) or any(x <= 0.0 for x in positive):
            raise ValueError("length, height, and radius must be positive")
        if self.height_m <= self.radius_m:
            raise ValueError("wire height must exceed wire radius")
        loads = np.asarray(
            [self.left_load_ohm, self.right_load_ohm], dtype=np.complex128
        )
        if np.any(~np.isfinite(loads)) or np.any(loads.real < 0.0):
            raise ValueError(
                "load impedances must be finite and have non-negative resistance"
            )
        if not np.isfinite(self.orientation_rad) or not np.isfinite(
            self.origin_x_m
        ):
            raise ValueError("orientation_rad and origin_x_m must be finite")
        if self.loss_model not in {"lossless", "copper"}:
            raise ValueError("loss_model must be 'lossless' or 'copper'")
        if (
            not np.isfinite(self.copper_conductivity_s_m)
            or self.copper_conductivity_s_m <= 0.0
        ):
            raise ValueError("copper conductivity must be finite and positive")


def line_parameters(
    frequency_hz: ArrayLike, model: WireOverGround
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return quasi-TEM R', L', G', C' in SI units."""
    frequency = np.asarray(frequency_hz, dtype=np.float64)
    if np.any(~np.isfinite(frequency)) or np.any(frequency <= 0.0):
        raise ValueError("frequencies must be finite and positive")

    log_ratio = np.log(2.0 * model.height_m / model.radius_m)
    inductance = np.full_like(frequency, MU0 * log_ratio / (2.0 * np.pi))
    capacitance = np.full_like(frequency, 2.0 * np.pi * EPS0 / log_ratio)
    conductance = np.zeros_like(frequency)
    if model.loss_model == "copper":
        surface_resistance = np.sqrt(
            np.pi * frequency * MU0 / model.copper_conductivity_s_m
        )
        resistance = surface_resistance / (2.0 * np.pi * model.radius_m)
    else:
        resistance = np.zeros_like(frequency)
    return resistance, inductance, conductance, capacitance


def plane_wave_source_coefficients(
    frequency_hz: ArrayLike,
    theta_rad: ArrayLike,
    phi_rad: ArrayLike,
    eta_rad: ArrayLike,
    model: WireOverGround,
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
    """Return E_parallel/E0, V_external/E0, and longitudinal wave number.

    Angles use the convention in ``docs/FIELD_TO_LINE_COUPLING.md``.
    The PEC-reflected plane wave is included; the wire itself is not.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64)
    theta, phi, eta = np.broadcast_arrays(
        np.asarray(theta_rad, dtype=np.float64),
        np.asarray(phi_rad, dtype=np.float64),
        np.asarray(eta_rad, dtype=np.float64),
    )
    if (
        np.any(~np.isfinite(frequency))
        or np.any(frequency <= 0.0)
        or np.any(~np.isfinite(theta))
        or np.any(~np.isfinite(phi))
        or np.any(~np.isfinite(eta))
    ):
        raise ValueError("frequency and angles must be finite; frequency > 0")
    if np.any(theta < 0.0) or np.any(theta > np.pi / 2.0):
        raise ValueError("theta_rad must lie in [0, pi/2]")

    relative_azimuth = phi - model.orientation_rad
    wave_number = 2.0 * np.pi * frequency / C0
    normal_phase = wave_number * model.height_m * np.cos(theta)
    parallel_field = 2j * np.sin(normal_phase) * (
        -np.cos(eta) * np.sin(relative_azimuth)
        + np.sin(eta)
        * np.cos(theta)
        * np.cos(relative_azimuth)
    )
    external_voltage = (
        -2.0
        * np.sin(eta)
        * np.sin(theta)
        * model.height_m
        * np.sinc(normal_phase / np.pi)
    )
    longitudinal_wave_number = (
        wave_number * np.sin(theta) * np.cos(relative_azimuth)
    )
    return (
        np.asarray(parallel_field, dtype=np.complex128),
        np.asarray(external_voltage, dtype=np.float64),
        np.asarray(longitudinal_wave_number, dtype=np.float64),
    )


def plane_wave_electric_field(
    frequency_hz: float,
    positions_xyz_m: ArrayLike,
    theta_rad: float,
    phi_rad: float,
    eta_rad: float,
    amplitude_v_m: complex = 1.0,
) -> NDArray[np.complex128]:
    """Evaluate the incident-plus-reflected electric field in free space."""
    positions = np.asarray(positions_xyz_m, dtype=np.float64)
    if positions.shape[-1:] != (3,) or np.any(~np.isfinite(positions)):
        raise ValueError("positions_xyz_m must be finite with final dimension 3")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be finite and positive")
    if not np.isfinite(theta_rad) or not 0.0 <= theta_rad <= np.pi / 2.0:
        raise ValueError("theta_rad must lie in [0, pi/2]")
    if not np.isfinite(phi_rad) or not np.isfinite(eta_rad):
        raise ValueError("angles must be finite")
    if not np.isfinite(amplitude_v_m):
        raise ValueError("amplitude_v_m must be finite")

    q = np.array([np.cos(phi_rad), np.sin(phi_rad), 0.0])
    s = np.array([-np.sin(phi_rad), np.cos(phi_rad), 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    incident_direction = (
        np.sin(theta_rad) * q - np.cos(theta_rad) * z_axis
    )
    reflected_direction = (
        np.sin(theta_rad) * q + np.cos(theta_rad) * z_axis
    )
    incident_p = np.cos(theta_rad) * q + np.sin(theta_rad) * z_axis
    reflected_p = np.cos(theta_rad) * q - np.sin(theta_rad) * z_axis
    incident_polarization = (
        np.cos(eta_rad) * s + np.sin(eta_rad) * incident_p
    )
    reflected_polarization = (
        np.cos(eta_rad) * s + np.sin(eta_rad) * reflected_p
    )
    wave_number = 2.0 * np.pi * frequency_hz / C0
    incident_phase = np.exp(
        -1j * wave_number * np.einsum("...i,i->...", positions, incident_direction)
    )
    reflected_phase = np.exp(
        -1j * wave_number * np.einsum("...i,i->...", positions, reflected_direction)
    )
    return amplitude_v_m * (
        incident_phase[..., None] * incident_polarization
        - reflected_phase[..., None] * reflected_polarization
    )


def transfer_spectrum(
    frequency_hz: ArrayLike,
    theta_rad: ArrayLike,
    phi_rad: ArrayLike,
    eta_rad: ArrayLike,
    model: WireOverGround,
) -> NDArray[np.complex128]:
    """Compute left-load voltage per incident-field amplitude.

    Returns an array with shape ``(n_angle_cases, n_frequencies)``. The
    transfer has units of metres (V divided by V/m).
    """
    frequencies = np.asarray(frequency_hz, dtype=np.float64).reshape(1, -1)
    theta, phi, eta = np.broadcast_arrays(
        np.atleast_1d(np.asarray(theta_rad, dtype=np.float64)),
        np.atleast_1d(np.asarray(phi_rad, dtype=np.float64)),
        np.atleast_1d(np.asarray(eta_rad, dtype=np.float64)),
    )
    theta = theta.reshape(-1, 1)
    phi = phi.reshape(-1, 1)
    eta = eta.reshape(-1, 1)

    source, external_voltage, longitudinal_wave_number = (
        plane_wave_source_coefficients(
            frequencies,
            theta,
            phi,
            eta,
            model,
        )
    )
    resistance, inductance, conductance, capacitance = line_parameters(
        frequencies, model
    )
    omega = 2.0 * np.pi * frequencies
    series_impedance = resistance + 1j * omega * inductance
    shunt_admittance = conductance + 1j * omega * capacitance
    gamma = np.sqrt(series_impedance * shunt_admittance)
    gamma_length = gamma * model.length_m
    sinh_over_gamma = np.divide(
        np.sinh(gamma_length),
        gamma,
        out=np.full_like(gamma, model.length_m, dtype=np.complex128),
        where=np.abs(gamma) > 1e-14,
    )
    phi_00 = np.cosh(gamma_length)
    phi_01 = -series_impedance * sinh_over_gamma
    phi_10 = -shunt_admittance * sinh_over_gamma
    phi_11 = phi_00

    denominator = -(longitudinal_wave_number**2 + gamma**2)
    if np.any(np.abs(denominator) < 1e-18):
        raise FloatingPointError(
            "lossless phase-matched source is singular in the reduced TL model"
        )
    particular_voltage = (
        -1j * longitudinal_wave_number * source / denominator
    )
    particular_current = (
        -shunt_admittance * source / denominator
    )

    left_impedance = model.left_load_ohm
    right_impedance = model.right_load_ohm
    phase_at_right = np.exp(
        -1j * longitudinal_wave_number * model.length_m
    )
    boundary_matrix = np.empty(
        (len(theta), len(frequencies.ravel()), 2, 2),
        dtype=np.complex128,
    )
    boundary_matrix[..., 0, 0] = 1.0
    boundary_matrix[..., 0, 1] = left_impedance
    boundary_matrix[..., 1, 0] = phi_00 - right_impedance * phi_10
    boundary_matrix[..., 1, 1] = phi_01 - right_impedance * phi_11
    boundary_rhs = np.empty(
        (len(theta), len(frequencies.ravel()), 2),
        dtype=np.complex128,
    )
    boundary_rhs[..., 0] = (
        -external_voltage
        - particular_voltage
        - left_impedance * particular_current
    )
    boundary_rhs[..., 1] = -phase_at_right * (
        external_voltage
        + particular_voltage
        - right_impedance * particular_current
    )
    homogeneous_initial = np.linalg.solve(
        boundary_matrix, boundary_rhs[..., None]
    )[..., 0]
    scattered_voltage_left = (
        homogeneous_initial[..., 0] + particular_voltage
    )
    origin_phase = np.exp(
        -1j * longitudinal_wave_number * model.origin_x_m
    )
    return (scattered_voltage_left + external_voltage) * origin_phase


def solve_profile_ivp(
    frequency_hz: float,
    theta_rad: float,
    phi_rad: float,
    eta_rad: float,
    positions_m: ArrayLike,
    model: WireOverGround,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Independent solve_ivp boundary-value reference for one configuration."""
    positions = np.asarray(positions_m, dtype=np.float64)
    if (
        positions.ndim != 1
        or len(positions) == 0
        or np.any(~np.isfinite(positions))
        or np.any(positions < 0.0)
        or np.any(positions > model.length_m)
    ):
        raise ValueError("positions_m must lie within the line")

    source, external_voltage, longitudinal_wave_number = (
        plane_wave_source_coefficients(
            frequency_hz,
            theta_rad,
            phi_rad,
            eta_rad,
            model,
        )
    )
    source = complex(np.asarray(source).item())
    external_voltage = float(np.asarray(external_voltage).item())
    longitudinal_wave_number = float(
        np.asarray(longitudinal_wave_number).item()
    )
    resistance, inductance, conductance, capacitance = line_parameters(
        frequency_hz, model
    )
    omega = 2.0 * np.pi * frequency_hz
    matrix = np.array(
        [
            [0.0, -(resistance.item() + 1j * omega * inductance.item())],
            [-(conductance.item() + 1j * omega * capacitance.item()), 0.0],
        ],
        dtype=np.complex128,
    )

    def rhs(position: float, state: NDArray[np.complex128]) -> NDArray[np.complex128]:
        fundamental = state[:4].reshape(2, 2)
        particular = state[4:]
        forcing = np.array(
            [source * np.exp(-1j * longitudinal_wave_number * position), 0.0j]
        )
        return np.concatenate(
            ((matrix @ fundamental).reshape(-1), matrix @ particular + forcing)
        )

    evaluation_positions = np.unique(
        np.concatenate((positions, [0.0, model.length_m]))
    )
    initial = np.array(
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.complex128
    )
    solution = solve_ivp(
        rhs,
        (0.0, model.length_m),
        initial,
        t_eval=evaluation_positions,
        rtol=2e-10,
        atol=2e-12,
    )
    if not solution.success:
        raise RuntimeError(f"line reference integration failed: {solution.message}")

    terminal_index = int(np.searchsorted(evaluation_positions, model.length_m))
    terminal_fundamental = solution.y[:4, terminal_index].reshape(2, 2)
    terminal_particular = solution.y[4:, terminal_index]
    left_row = np.array([1.0, model.left_load_ohm], dtype=np.complex128)
    right_row = np.array([1.0, -model.right_load_ohm], dtype=np.complex128)
    boundary_matrix = np.vstack(
        (left_row, right_row @ terminal_fundamental)
    )
    right_phase = np.exp(
        -1j * longitudinal_wave_number * model.length_m
    )
    boundary_values = np.array(
        [
            -external_voltage,
            -external_voltage * right_phase - right_row @ terminal_particular,
        ],
        dtype=np.complex128,
    )
    initial_state = np.linalg.solve(boundary_matrix, boundary_values)

    selected = np.searchsorted(evaluation_positions, positions)
    fundamental = solution.y[:4, selected].T.reshape(-1, 2, 2)
    particular = solution.y[4:, selected].T
    scattered = np.einsum("nij,j->ni", fundamental, initial_state) + particular
    external = external_voltage * np.exp(
        -1j * longitudinal_wave_number * positions
    )
    voltage = scattered[:, 0] + external
    current = scattered[:, 1]
    origin_phase = np.exp(
        -1j * longitudinal_wave_number * model.origin_x_m
    )
    return voltage * origin_phase, current * origin_phase
