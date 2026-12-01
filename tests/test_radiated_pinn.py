import numpy as np
import pytest
import torch
from torch import nn

from iemi_pinn.field_to_line import (
    WireOverGround,
    plane_wave_source_coefficients,
)
from iemi_pinn.radiated_pinn import (
    RadiatedWirePINN,
    boundary_loss,
    build_case_features,
    build_profile_targets,
    pde_loss,
)


class ZeroModel(nn.Module):
    def forward(self, features):
        return (features[:, :1] * 0.0).expand(-1, 4)


def test_zero_coupling_features_and_reference_are_zero():
    model = WireOverGround()
    positions = np.linspace(0.0, 1.0, 5)
    features = build_case_features(
        positions,
        900e6,
        theta_rad=0.0,
        phi_rad=0.0,
        eta_rad=0.0,
        model=model,
    )
    targets = build_profile_targets(
        900e6,
        theta_rad=0.0,
        phi_rad=0.0,
        eta_rad=0.0,
        position_norm=positions,
        model=model,
    )
    assert features.shape == (5, 16)
    np.testing.assert_allclose(features[:, 3:7], 0.0, atol=1e-14)
    np.testing.assert_allclose(targets, 0.0, atol=1e-10)


def test_shifted_origin_preserves_complex_source_features():
    model = WireOverGround(origin_x_m=-0.5)
    frequency_hz = 900e6
    theta, phi, eta = np.deg2rad([45.0, 0.0, 90.0])
    features = build_case_features(
        np.array([0.0, 0.5, 1.0]),
        frequency_hz,
        theta,
        phi,
        eta,
        model,
    )
    source, external_voltage, longitudinal_wave_number = (
        plane_wave_source_coefficients(
            frequency_hz, theta, phi, eta, model
        )
    )
    origin_phase = np.exp(
        -1j
        * float(np.asarray(longitudinal_wave_number).item())
        * model.origin_x_m
    )
    np.testing.assert_allclose(
        features[0, 3] + 1j * features[0, 4],
        complex(np.asarray(source).item()) * origin_phase,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        features[0, 5] + 1j * features[0, 6],
        complex(np.asarray(external_voltage).item())
        * origin_phase
        / model.length_m,
        rtol=1e-6,
    )

    positions = np.linspace(0.0, 1.0, 5)
    centered_targets = build_profile_targets(
        frequency_hz,
        theta,
        phi,
        eta,
        positions,
        WireOverGround(),
    )
    shifted_targets = build_profile_targets(
        frequency_hz,
        theta,
        phi,
        eta,
        positions,
        model,
    )
    expected_phase = origin_phase
    centered_voltage = centered_targets[:, 0] + 1j * centered_targets[:, 1]
    shifted_voltage = shifted_targets[:, 0] + 1j * shifted_targets[:, 1]
    centered_current = centered_targets[:, 2] + 1j * centered_targets[:, 3]
    shifted_current = shifted_targets[:, 2] + 1j * shifted_targets[:, 3]
    np.testing.assert_allclose(
        shifted_voltage, centered_voltage * expected_phase, rtol=1e-6
    )
    np.testing.assert_allclose(
        shifted_current, centered_current * expected_phase, rtol=1e-6
    )


def test_zero_coupling_has_zero_pde_and_terminal_residuals():
    model = WireOverGround()
    features = torch.from_numpy(
        build_case_features(
            np.array([0.3, 0.7]),
            900e6,
            theta_rad=0.0,
            phi_rad=0.0,
            eta_rad=0.0,
            model=model,
        )
    )
    zero_model = ZeroModel()
    assert pde_loss(zero_model, features).item() == pytest.approx(0.0)
    assert boundary_loss(zero_model, features).item() == pytest.approx(0.0)


def test_radiated_pinn_accepts_dimensionless_case_features():
    model = WireOverGround()
    features = torch.from_numpy(
        build_case_features(
            np.array([0.25, 0.75]),
            900e6,
            theta_rad=np.deg2rad(45.0),
            phi_rad=0.0,
            eta_rad=np.pi / 2,
            model=model,
        )
    )
    pinn = RadiatedWirePINN(width=8, hidden_layers=2)
    prediction = pinn(features)
    assert prediction.shape == (2, 4)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(pde_loss(pinn, features))
    assert torch.isfinite(boundary_loss(pinn, features))


@pytest.mark.parametrize(
    "positions",
    [np.array([]), np.array([-0.1, 0.5]), np.array([0.5, 1.1])],
)
def test_case_features_reject_positions_outside_line(positions):
    with pytest.raises(ValueError, match="position_norm"):
        build_case_features(
            positions,
            900e6,
            theta_rad=0.0,
            phi_rad=0.0,
            eta_rad=0.0,
            model=WireOverGround(),
        )
