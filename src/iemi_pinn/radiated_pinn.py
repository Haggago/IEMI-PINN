"""Source-conditioned PINN for the unshielded wire-over-ground line model."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .field_to_line import (
    C0,
    WireOverGround,
    line_parameters,
    plane_wave_source_coefficients,
    solve_profile_ivp,
)

FREQUENCY_SCALE_HZ = 1.5e9
LENGTH_SCALE_M = 1.0
REFERENCE_IMPEDANCE_OHM = 50.0
FEATURE_COUNT = 16
FEATURE_INPUT_SCALES = (
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    0.1,
    0.1,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    100.0,
    1.0,
    10.0,
    1.0,
)


def build_case_features(
    position_norm: np.ndarray,
    frequency_hz: float,
    theta_rad: float,
    phi_rad: float,
    eta_rad: float,
    model: WireOverGround,
) -> np.ndarray:
    """Build dimensionless inputs from the incident-field and line model.

    Voltage and current outputs are normalized by E0*L and E0*L/Zref,
    respectively. Angles enter through the derived source and longitudinal
    phase, rather than as unrelated categorical labels.
    """
    positions = np.asarray(position_norm, dtype=np.float64)
    if (
        positions.ndim != 1
        or positions.size == 0
        or np.any(~np.isfinite(positions))
        or np.any((positions < 0.0) | (positions > 1.0))
    ):
        raise ValueError("position_norm must be finite and lie in [0, 1]")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be finite and positive")

    source, external_voltage, longitudinal_wave_number = (
        plane_wave_source_coefficients(
            frequency_hz, theta_rad, phi_rad, eta_rad, model
        )
    )
    source = complex(np.asarray(source).item())
    external_voltage = complex(np.asarray(external_voltage).item())
    longitudinal_wave_number = float(
        np.asarray(longitudinal_wave_number).item()
    )
    origin_phase = np.exp(
        -1j * longitudinal_wave_number * model.origin_x_m
    )
    source *= origin_phase
    external_voltage *= origin_phase
    resistance, inductance, conductance, capacitance = line_parameters(
        frequency_hz, model
    )
    omega = 2.0 * np.pi * frequency_hz
    zref = REFERENCE_IMPEDANCE_OHM
    length = model.length_m
    wave_number = omega / C0

    static_features = np.array(
        [
            frequency_hz / FREQUENCY_SCALE_HZ,
            longitudinal_wave_number / wave_number,
            source.real,
            source.imag,
            external_voltage.real / length,
            external_voltage.imag / length,
            model.left_load_ohm.real / zref,
            model.left_load_ohm.imag / zref,
            model.right_load_ohm.real / zref,
            model.right_load_ohm.imag / zref,
            resistance.item() * length / zref,
            omega * inductance.item() * length / zref,
            conductance.item() * length * zref,
            omega * capacitance.item() * length * zref,
            length / LENGTH_SCALE_M,
        ],
        dtype=np.float64,
    )
    features = np.empty((positions.size, FEATURE_COUNT), dtype=np.float64)
    features[:, 0] = positions
    features[:, 1:] = static_features
    return features.astype(np.float32)


def build_profile_targets(
    frequency_hz: float,
    theta_rad: float,
    phi_rad: float,
    eta_rad: float,
    position_norm: np.ndarray,
    model: WireOverGround,
) -> np.ndarray:
    """Return normalized scattered voltage/current targets from the IVP solve."""
    positions = np.asarray(position_norm, dtype=np.float64)
    voltage, current = solve_profile_ivp(
        frequency_hz,
        theta_rad,
        phi_rad,
        eta_rad,
        positions * model.length_m,
        model,
    )
    _, external_voltage, longitudinal_wave_number = (
        plane_wave_source_coefficients(
            frequency_hz, theta_rad, phi_rad, eta_rad, model
        )
    )
    longitudinal_wave_number = float(
        np.asarray(longitudinal_wave_number).item()
    )
    origin_phase = np.exp(-1j * longitudinal_wave_number * model.origin_x_m)
    external = (
        complex(np.asarray(external_voltage).item())
        * origin_phase
        * np.exp(-1j * longitudinal_wave_number * positions * model.length_m)
    )
    scattered_voltage = (voltage - external) / model.length_m
    normalized_current = (
        current * REFERENCE_IMPEDANCE_OHM / model.length_m
    )
    return np.column_stack(
        (
            scattered_voltage.real,
            scattered_voltage.imag,
            normalized_current.real,
            normalized_current.imag,
        )
    ).astype(np.float32)


class RadiatedWirePINN(nn.Module):
    """Predict normalized complex scattered voltage and line current."""

    def __init__(self, width: int = 64, hidden_layers: int = 5):
        super().__init__()
        if width < 1 or hidden_layers < 1:
            raise ValueError("width and hidden_layers must be positive")
        layers: list[nn.Module] = [
            nn.Linear(FEATURE_COUNT + 4, width),
            nn.Tanh(),
        ]
        for _ in range(hidden_layers - 1):
            layers.extend((nn.Linear(width, width), nn.Tanh()))
        layers.append(nn.Linear(width, 4))
        self.network = nn.Sequential(*layers)
        self.register_buffer(
            "input_scales", torch.tensor(FEATURE_INPUT_SCALES)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
            raise ValueError(
                f"features must have shape (n, {FEATURE_COUNT})"
            )
        line_phase = (
            2.0
            * torch.pi
            * (features[:, 1] * FREQUENCY_SCALE_HZ)
            * (features[:, 15] * LENGTH_SCALE_M)
            * features[:, 0]
            / C0
        )
        source_phase = features[:, 2] * line_phase
        phase_features = torch.stack(
            (
                torch.sin(line_phase),
                torch.cos(line_phase),
                torch.sin(source_phase),
                torch.cos(source_phase),
            ),
            dim=1,
        )
        scaled_features = features / self.input_scales
        return self.network(
            torch.cat((scaled_features, phase_features), dim=1)
        )


def telegrapher_residuals(
    model: nn.Module, features: torch.Tensor
) -> torch.Tensor:
    """Evaluate the normalized complex Agrawal line-equation residuals."""
    coordinates = features.detach().clone().requires_grad_(True)
    prediction = model(coordinates)
    derivatives = [
        torch.autograd.grad(
            prediction[:, column].sum(),
            coordinates,
            create_graph=True,
        )[0][:, 0]
        for column in range(4)
    ]
    dv_re, dv_im, di_re, di_im = derivatives
    u = coordinates[:, 0]
    frequency_hz = coordinates[:, 1] * FREQUENCY_SCALE_HZ
    length_m = coordinates[:, 15] * LENGTH_SCALE_M
    phase = (
        coordinates[:, 2]
        * 2.0
        * torch.pi
        * frequency_hz
        * length_m
        / C0
    )
    source_re = coordinates[:, 3]
    source_im = coordinates[:, 4]
    cosine = torch.cos(phase * u)
    sine = torch.sin(phase * u)
    forcing_re = source_re * cosine + source_im * sine
    forcing_im = source_im * cosine - source_re * sine
    resistance = coordinates[:, 11]
    reactance = coordinates[:, 12]
    conductance = coordinates[:, 13]
    susceptance = coordinates[:, 14]

    residual_v_re = (
        dv_re + resistance * prediction[:, 2] - reactance * prediction[:, 3]
        - forcing_re
    )
    residual_v_im = (
        dv_im + resistance * prediction[:, 3] + reactance * prediction[:, 2]
        - forcing_im
    )
    residual_i_re = (
        di_re + conductance * prediction[:, 0] - susceptance * prediction[:, 1]
    )
    residual_i_im = (
        di_im + conductance * prediction[:, 1] + susceptance * prediction[:, 0]
    )
    return torch.stack(
        (residual_v_re, residual_v_im, residual_i_re, residual_i_im), dim=1
    )


def pde_loss(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    residuals = telegrapher_residuals(model, features)
    return residuals.square().mean()


def boundary_residuals(
    model: nn.Module, case_features: torch.Tensor
) -> torch.Tensor:
    """Evaluate physical total-voltage/load-current conditions at both ends."""
    left = case_features.detach().clone()
    right = case_features.detach().clone()
    left[:, 0] = 0.0
    right[:, 0] = 1.0
    left_prediction = model(left)
    right_prediction = model(right)

    left_voltage = torch.complex(
        left_prediction[:, 0], left_prediction[:, 1]
    ) + torch.complex(left[:, 5], left[:, 6])
    left_current = torch.complex(
        left_prediction[:, 2], left_prediction[:, 3]
    )
    z_left = torch.complex(left[:, 7], left[:, 8])
    right_phase = (
        right[:, 2]
        * 2.0
        * torch.pi
        * (right[:, 1] * FREQUENCY_SCALE_HZ)
        * (right[:, 15] * LENGTH_SCALE_M)
        / C0
    )
    right_external_phase = torch.polar(
        torch.ones_like(right_phase), -right_phase
    )
    external_voltage = torch.complex(right[:, 5], right[:, 6])
    right_voltage = torch.complex(
        right_prediction[:, 0], right_prediction[:, 1]
    ) + external_voltage * right_external_phase
    right_current = torch.complex(
        right_prediction[:, 2], right_prediction[:, 3]
    )
    z_right = torch.complex(right[:, 9], right[:, 10])
    left_residual = left_voltage + z_left * left_current
    right_residual = right_voltage - z_right * right_current
    return torch.stack(
        (
            left_residual.real,
            left_residual.imag,
            right_residual.real,
            right_residual.imag,
        ),
        dim=1,
    )


def boundary_loss(model: nn.Module, case_features: torch.Tensor) -> torch.Tensor:
    residuals = boundary_residuals(model, case_features)
    return residuals.square().mean()
