import numpy as np
import torch

from scripts.train_forced_lossy_tl_pinn import (
    ForcedLossyTLPINN,
    LOAD_IMPEDANCE_OHM,
    SOURCE_IMPEDANCE_OHM,
    coax_line_parameters,
    distributed_source,
    frequency_split,
    solve_reference,
)


def test_frequency_split_has_disjoint_complete_groups():
    frequencies = np.linspace(300e6, 1.5e9, 17)
    train, validation, test = frequency_split(frequencies)
    assert not set(train) & set(validation)
    assert not set(train) & set(test)
    assert not set(validation) & set(test)
    assert set(np.concatenate((train, validation, test))) == set(frequencies)


def test_lossy_line_parameters_and_distributed_source_are_finite():
    resistance, inductance, conductance, capacitance = coax_line_parameters(1e9)
    assert resistance > 0.0
    assert inductance > 0.0
    assert conductance > 0.0
    assert capacitance > 0.0
    source = distributed_source(np.linspace(0.0, 1.0, 11), 1e9)
    assert np.all(np.isfinite(source))
    assert np.max(np.abs(source)) > 0.0


def test_reference_solution_satisfies_endpoint_impedances():
    profile = solve_reference(900e6, np.array([0.0, 0.5, 1.0]))
    left_boundary = profile[0, 0] + SOURCE_IMPEDANCE_OHM * profile[0, 1]
    right_boundary = profile[-1, 0] - LOAD_IMPEDANCE_OHM * profile[-1, 1]
    assert abs(left_boundary) < 1e-8
    assert abs(right_boundary) < 1e-8
    assert np.all(np.isfinite(profile))


def test_source_aware_pinn_outputs_finite_fields_and_position_gradients():
    model = ForcedLossyTLPINN(width=8, layers=2)
    coordinates = torch.tensor(
        [[0.25, 0.4], [0.75, 0.6]],
        dtype=torch.float32,
        requires_grad=True,
    )
    fields = model(coordinates)
    gradients = torch.autograd.grad(fields.sum(), coordinates)[0]
    assert fields.shape == (2, 4)
    assert torch.all(torch.isfinite(fields))
    assert torch.all(torch.isfinite(gradients))
