import numpy as np
import torch

from scripts.train_openems_coax_pinn import (
    CoaxPINN,
    coax_pde_loss,
    estimate_mesh_phase_factor,
    frequency_split,
)


def test_frequency_split_keeps_complete_groups_disjoint():
    frequencies = np.linspace(300e6, 1.5e9, 17)
    train, validation, test = frequency_split(frequencies)

    assert not set(train) & set(validation)
    assert not set(train) & set(test)
    assert not set(validation) & set(test)
    assert set(np.concatenate((train, validation, test))) == set(frequencies)
    assert len(validation) == 3
    assert len(test) == 3


def test_hard_constrained_pinn_satisfies_the_tem_equations():
    frequency_min_hz = 300e6
    frequency_span_hz = 1.2e9
    length_m = 1.0
    epsilon_r = 2.1
    model = CoaxPINN(
        length_m,
        epsilon_r,
        frequency_min_hz,
        frequency_span_hz,
        mesh_phase_factor=1.04,
        width=8,
    )
    coordinates = torch.tensor(
        [[0.1, 0.0], [0.4, 0.5], [0.8, 1.0]], dtype=torch.float32
    )
    loss = coax_pde_loss(
        model,
        coordinates,
        frequency_min_hz,
        frequency_span_hz,
        length_m,
        epsilon_r,
    )

    assert loss.item() < 1e-10


def test_mesh_phase_calibration_uses_the_supplied_profiles():
    positions = np.linspace(0.1, 0.9, 17)
    frequencies = np.array([400e6, 800e6, 1.2e9])
    expected_factor = 1.0375
    profiles = []
    for frequency in frequencies:
        phase = (
            2
            * np.pi
            * frequency
            * np.sqrt(2.1)
            / 299_792_458.0
            * expected_factor
            * positions
        )
        real = np.cos(phase)
        imag = -np.sin(phase)
        profiles.append(
            np.column_stack((real, imag, real, imag))
        )

    factor = estimate_mesh_phase_factor(
        positions, np.array(profiles), frequencies, 1.0, 2.1
    )

    assert abs(factor - expected_factor) < 1e-4
