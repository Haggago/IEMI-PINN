#!/usr/bin/env python3
"""Benchmark a source-driven lossy coax TL PINN against an independent ODE solve.

The distributed source is manufactured for equation verification; it is not
derived from an incident-field/full-wave coupling model.
"""

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch import nn


C0 = 299_792_458.0
MU0 = 4.0 * np.pi * 1e-7
EPS0 = 1.0 / (MU0 * C0**2)
LENGTH_M = 1.0
EPSILON_R = 2.1
INNER_RADIUS_M = 1.0e-3
SHIELD_INNER_RADIUS_M = 3.345e-3
COPPER_CONDUCTIVITY_S_M = 5.8e7
DIELECTRIC_LOSS_TANGENT = 2.0e-4
FREQUENCY_MIN_HZ = 300.0e6
FREQUENCY_MAX_HZ = 1.5e9
SOURCE_AMPLITUDE_V_M = 0.1
SOURCE_WIDTH_NORM = 0.18
SOURCE_COS_THETA = 0.5
SOURCE_IMPEDANCE_OHM = 50.0
LOAD_IMPEDANCE_OHM = 50.0
REFERENCE_IMPEDANCE_OHM = 50.0
VOLTAGE_SCALE_V = 0.1
LINE_RESIDUAL_SCALE = 10.0
PDE_LOSS_WEIGHT = 0.01
BOUNDARY_LOSS_WEIGHT = 0.1
PROFILE_DATA_LOSS_WEIGHT = 1.0


def coax_line_parameters(frequency_hz):
    """Return frequency-dependent per-unit-length R, L, G, C for the coax."""
    frequency_hz = float(frequency_hz)
    if not np.isfinite(frequency_hz) or frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be finite and positive")

    log_radius_ratio = np.log(SHIELD_INNER_RADIUS_M / INNER_RADIUS_M)
    permeability = MU0
    permittivity = EPS0 * EPSILON_R
    inductance_h_m = permeability * log_radius_ratio / (2.0 * np.pi)
    capacitance_f_m = 2.0 * np.pi * permittivity / log_radius_ratio
    surface_resistance_ohm = np.sqrt(
        np.pi * frequency_hz * permeability / COPPER_CONDUCTIVITY_S_M
    )
    resistance_ohm_m = surface_resistance_ohm / (2.0 * np.pi) * (
        1.0 / INNER_RADIUS_M + 1.0 / SHIELD_INNER_RADIUS_M
    )
    omega = 2.0 * np.pi * frequency_hz
    conductance_s_m = (
        omega * capacitance_f_m * DIELECTRIC_LOSS_TANGENT
    )
    return resistance_ohm_m, inductance_h_m, conductance_s_m, capacitance_f_m


def distributed_source(z_m, frequency_hz):
    """Smooth distributed voltage source used only for the manufactured test."""
    position_norm = np.asarray(z_m) / LENGTH_M
    omega = 2.0 * np.pi * frequency_hz
    envelope = SOURCE_AMPLITUDE_V_M * np.exp(
        -0.5 * ((position_norm - 0.5) / SOURCE_WIDTH_NORM) ** 2
    )
    phase = (
        omega
        * (np.asarray(z_m) - 0.5 * LENGTH_M)
        * SOURCE_COS_THETA
        / C0
    )
    return envelope * np.exp(1j * phase)


def frequency_split(frequencies_hz):
    """Split complete frequencies into deterministic train/validation/test sets."""
    frequencies_hz = np.asarray(frequencies_hz, dtype=np.float64)
    if frequencies_hz.ndim != 1 or len(frequencies_hz) < 8:
        raise ValueError("At least eight distinct frequencies are required")
    test_indices = np.arange(2, len(frequencies_hz), 5)
    validation_indices = np.arange(4, len(frequencies_hz), 5)
    held_out = np.union1d(test_indices, validation_indices)
    train_indices = np.setdiff1d(np.arange(len(frequencies_hz)), held_out)
    return (
        frequencies_hz[train_indices],
        frequencies_hz[validation_indices],
        frequencies_hz[test_indices],
    )


def solve_reference(frequency_hz, positions_norm):
    """Solve the forced complex TL boundary-value problem using SciPy IVPs."""
    positions_norm = np.asarray(positions_norm, dtype=np.float64)
    if (
        positions_norm.ndim != 1
        or not len(positions_norm)
        or np.any(~np.isfinite(positions_norm))
        or np.any(positions_norm < 0.0)
        or np.any(positions_norm > 1.0)
    ):
        raise ValueError("positions_norm must be finite and lie in [0, 1]")

    resistance, inductance, conductance, capacitance = coax_line_parameters(
        frequency_hz
    )
    omega = 2.0 * np.pi * frequency_hz
    series_impedance = resistance + 1j * omega * inductance
    shunt_admittance = conductance + 1j * omega * capacitance
    system_matrix = np.array(
        [[0.0, -series_impedance], [-shunt_admittance, 0.0]],
        dtype=np.complex128,
    )
    right_boundary = np.array(
        [1.0, -LOAD_IMPEDANCE_OHM], dtype=np.complex128
    )
    left_boundary = np.array(
        [1.0, SOURCE_IMPEDANCE_OHM], dtype=np.complex128
    )

    def source_vector(z_m):
        return np.array(
            [distributed_source(z_m, frequency_hz), 0.0j],
            dtype=np.complex128,
        )

    def augmented_rhs(z_m, state):
        fundamental = state[:4].reshape(2, 2)
        particular = state[4:]
        return np.concatenate(
            (
                (system_matrix @ fundamental).reshape(-1),
                system_matrix @ particular + source_vector(z_m),
            )
        )

    augmented_initial = np.array(
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.complex128
    )
    propagator = solve_ivp(
        augmented_rhs,
        (0.0, LENGTH_M),
        augmented_initial,
        t_eval=[LENGTH_M],
        rtol=2e-10,
        atol=2e-12,
    )
    if not propagator.success:
        raise RuntimeError(f"Reference propagator failed: {propagator.message}")
    fundamental = propagator.y[:4, -1].reshape(2, 2)
    particular = propagator.y[4:, -1]

    boundary_matrix = np.vstack(
        (left_boundary, right_boundary @ fundamental)
    )
    boundary_values = np.array(
        [0.0j, -(right_boundary @ particular)], dtype=np.complex128
    )
    initial_state = np.linalg.solve(boundary_matrix, boundary_values)

    def line_rhs(z_m, state):
        return system_matrix @ state + source_vector(z_m)

    solution = solve_ivp(
        line_rhs,
        (0.0, LENGTH_M),
        initial_state,
        t_eval=positions_norm * LENGTH_M,
        rtol=2e-10,
        atol=2e-12,
    )
    if not solution.success:
        raise RuntimeError(f"Reference field solve failed: {solution.message}")
    return solution.y.T


class ForcedLossyTLPINN(nn.Module):
    """Map position/frequency/source features to normalized complex V and I."""

    def __init__(self, width=64, layers=4):
        super().__init__()
        blocks = [nn.Linear(8, width), nn.Tanh()]
        for _ in range(layers - 1):
            blocks.extend((nn.Linear(width, width), nn.Tanh()))
        blocks.append(nn.Linear(width, 4))
        self.network = nn.Sequential(*blocks)

    def forward(self, coordinates):
        position_norm = coordinates[:, 0:1]
        frequency_norm = coordinates[:, 1:2]
        frequency_hz = (
            FREQUENCY_MIN_HZ
            + frequency_norm * (FREQUENCY_MAX_HZ - FREQUENCY_MIN_HZ)
        )
        omega = 2.0 * torch.pi * frequency_hz
        beta_line = omega * np.sqrt(MU0 * EPS0 * EPSILON_R)
        line_phase = beta_line * LENGTH_M * position_norm
        source_phase = (
            omega
            * (position_norm * LENGTH_M - 0.5 * LENGTH_M)
            * SOURCE_COS_THETA
            / C0
        )
        source_envelope = (
            SOURCE_AMPLITUDE_V_M
            * torch.exp(
                -0.5
                * ((position_norm - 0.5) / SOURCE_WIDTH_NORM) ** 2
            )
            * LENGTH_M
            / VOLTAGE_SCALE_V
        )
        source_real = source_envelope * torch.cos(source_phase)
        source_imag = source_envelope * torch.sin(source_phase)
        features = torch.cat(
            (
                coordinates,
                torch.sin(line_phase),
                torch.cos(line_phase),
                torch.sin(2.0 * line_phase),
                torch.cos(2.0 * line_phase),
                source_real,
                source_imag,
            ),
            dim=1,
        )
        return self.network(features)


def _torch_line_coefficients(frequency_hz):
    omega = 2.0 * torch.pi * frequency_hz
    log_radius_ratio = np.log(SHIELD_INNER_RADIUS_M / INNER_RADIUS_M)
    inductance = MU0 * log_radius_ratio / (2.0 * np.pi)
    capacitance = (
        2.0 * np.pi * EPS0 * EPSILON_R / log_radius_ratio
    )
    surface_resistance = torch.sqrt(
        torch.pi * frequency_hz * MU0 / COPPER_CONDUCTIVITY_S_M
    )
    resistance = surface_resistance / (2.0 * torch.pi) * (
        1.0 / INNER_RADIUS_M + 1.0 / SHIELD_INNER_RADIUS_M
    )
    conductance = omega * capacitance * DIELECTRIC_LOSS_TANGENT
    a_v_real = LENGTH_M * resistance / REFERENCE_IMPEDANCE_OHM
    a_v_imag = LENGTH_M * omega * inductance / REFERENCE_IMPEDANCE_OHM
    a_i_real = (
        LENGTH_M * REFERENCE_IMPEDANCE_OHM * conductance
    )
    a_i_imag = (
        LENGTH_M * REFERENCE_IMPEDANCE_OHM * omega * capacitance
    )
    return a_v_real, a_v_imag, a_i_real, a_i_imag


def _pde_loss(model, coordinates):
    coordinates = coordinates.detach().requires_grad_(True)
    fields = model(coordinates)
    derivatives = [
        torch.autograd.grad(
            fields[:, component].sum(),
            coordinates,
            create_graph=True,
            retain_graph=True,
        )[0][:, 0]
        for component in range(4)
    ]
    voltage_real, voltage_imag, current_real, current_imag = fields.unbind(1)
    voltage_real_s, voltage_imag_s, current_real_s, current_imag_s = derivatives
    frequency_hz = (
        FREQUENCY_MIN_HZ
        + coordinates[:, 1] * (FREQUENCY_MAX_HZ - FREQUENCY_MIN_HZ)
    )
    a_v_real, a_v_imag, a_i_real, a_i_imag = _torch_line_coefficients(
        frequency_hz
    )
    z_m = coordinates[:, 0] * LENGTH_M
    omega = 2.0 * torch.pi * frequency_hz
    envelope = SOURCE_AMPLITUDE_V_M * torch.exp(
        -0.5
        * ((coordinates[:, 0] - 0.5) / SOURCE_WIDTH_NORM) ** 2
    )
    phase = (
        omega
        * (z_m - 0.5 * LENGTH_M)
        * SOURCE_COS_THETA
        / C0
    )
    source_real = LENGTH_M * envelope * torch.cos(phase) / VOLTAGE_SCALE_V
    source_imag = LENGTH_M * envelope * torch.sin(phase) / VOLTAGE_SCALE_V

    voltage_residual_real = (
        voltage_real_s
        + a_v_real * current_real
        - a_v_imag * current_imag
        - source_real
    )
    voltage_residual_imag = (
        voltage_imag_s
        + a_v_real * current_imag
        + a_v_imag * current_real
        - source_imag
    )
    current_residual_real = (
        current_real_s
        + a_i_real * voltage_real
        - a_i_imag * voltage_imag
    )
    current_residual_imag = (
        current_imag_s
        + a_i_real * voltage_imag
        + a_i_imag * voltage_real
    )
    return sum(
        torch.mean((residual / LINE_RESIDUAL_SCALE) ** 2)
        for residual in (
            voltage_residual_real,
            voltage_residual_imag,
            current_residual_real,
            current_residual_imag,
        )
    )


def _boundary_loss(model, normalized_frequencies):
    frequencies = torch.as_tensor(normalized_frequencies, dtype=torch.float32)
    left_coordinates = torch.stack((torch.zeros_like(frequencies), frequencies), dim=1)
    right_coordinates = torch.stack((torch.ones_like(frequencies), frequencies), dim=1)
    left_fields = model(left_coordinates)
    right_fields = model(right_coordinates)
    source_ratio = SOURCE_IMPEDANCE_OHM / REFERENCE_IMPEDANCE_OHM
    load_ratio = LOAD_IMPEDANCE_OHM / REFERENCE_IMPEDANCE_OHM
    left_real = left_fields[:, 0] + source_ratio * left_fields[:, 2]
    left_imag = left_fields[:, 1] + source_ratio * left_fields[:, 3]
    right_real = right_fields[:, 0] - load_ratio * right_fields[:, 2]
    right_imag = right_fields[:, 1] - load_ratio * right_fields[:, 3]
    return sum(
        torch.mean(residual**2)
        for residual in (left_real, left_imag, right_real, right_imag)
    )


def _reference_grid(frequencies_hz, positions_norm):
    values = np.stack(
        [solve_reference(frequency, positions_norm) for frequency in frequencies_hz]
    )
    normalized = np.empty(
        (len(frequencies_hz), len(positions_norm), 4), dtype=np.float64
    )
    normalized[..., 0] = values[..., 0].real / VOLTAGE_SCALE_V
    normalized[..., 1] = values[..., 0].imag / VOLTAGE_SCALE_V
    normalized[..., 2] = (
        values[..., 1].real * REFERENCE_IMPEDANCE_OHM / VOLTAGE_SCALE_V
    )
    normalized[..., 3] = (
        values[..., 1].imag * REFERENCE_IMPEDANCE_OHM / VOLTAGE_SCALE_V
    )
    return values, normalized


def _predict_grid(model, frequencies_hz, positions_norm):
    position_grid, frequency_grid = np.meshgrid(
        positions_norm, frequencies_hz
    )
    frequency_norm = (
        frequency_grid - FREQUENCY_MIN_HZ
    ) / (FREQUENCY_MAX_HZ - FREQUENCY_MIN_HZ)
    coordinates = np.column_stack(
        (position_grid.ravel(), frequency_norm.ravel())
    )
    model.eval()
    with torch.no_grad():
        prediction = model(
            torch.as_tensor(coordinates, dtype=torch.float32)
        ).cpu().numpy()
    return prediction.reshape(len(frequencies_hz), len(positions_norm), 4)


def _interpolate_profiles(train_frequencies, train_values, query_frequencies):
    prediction = np.empty(
        (len(query_frequencies), train_values.shape[1], train_values.shape[2]),
        dtype=np.float64,
    )
    for position_index in range(train_values.shape[1]):
        for component_index in range(train_values.shape[2]):
            prediction[:, position_index, component_index] = np.interp(
                query_frequencies,
                train_frequencies,
                train_values[:, position_index, component_index],
            )
    return prediction


def _complex_relative_l2(prediction, reference, real_index, imag_index):
    prediction_complex = prediction[..., real_index] + 1j * prediction[..., imag_index]
    reference_complex = reference[..., real_index] + 1j * reference[..., imag_index]
    return float(
        np.linalg.norm(prediction_complex - reference_complex)
        / max(np.linalg.norm(reference_complex), np.finfo(float).eps)
    )


def _validation_relative_l2(model, frequencies_hz, positions_norm, reference):
    prediction = _predict_grid(model, frequencies_hz, positions_norm)
    voltage_error = _complex_relative_l2(prediction, reference, 0, 1)
    current_error = _complex_relative_l2(prediction, reference, 2, 3)
    return 0.5 * (voltage_error + current_error)


def train_model(
    model,
    train_frequencies_hz,
    train_reference,
    train_positions,
    validation_frequencies_hz,
    validation_reference,
    validation_positions,
    pretrain_epochs=5000,
    physics_epochs=500,
    collocation_points=1024,
    seed=2026,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_norm = (
        train_frequencies_hz - FREQUENCY_MIN_HZ
    ) / (FREQUENCY_MAX_HZ - FREQUENCY_MIN_HZ)
    best_validation = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = {
        "epoch": [],
        "pde_loss": [],
        "boundary_loss": [],
        "profile_data_loss": [],
        "validation_rel_l2": [],
    }

    def sample_profile_data(batch_size):
        frequency_indices = rng.integers(
            0, len(train_norm), size=batch_size
        )
        position_indices = rng.integers(
            0, len(train_positions), size=batch_size
        )
        coordinates = torch.as_tensor(
            np.column_stack(
                (
                    train_positions[position_indices],
                    train_norm[frequency_indices],
                )
            ),
            dtype=torch.float32,
        )
        targets = torch.as_tensor(
            train_reference[frequency_indices, position_indices],
            dtype=torch.float32,
        )
        return coordinates, targets

    train_coordinates = torch.as_tensor(
        np.column_stack(
            (
                np.tile(train_positions, len(train_norm)),
                np.repeat(train_norm, len(train_positions)),
            )
        ),
        dtype=torch.float32,
    )
    train_targets = torch.as_tensor(
        train_reference.reshape(-1, 4), dtype=torch.float32
    )

    def validate(epoch, pde_loss=np.nan, boundary_loss=np.nan, data_loss=np.nan):
        nonlocal best_validation, best_epoch, best_state
        validation_error = _validation_relative_l2(
            model,
            validation_frequencies_hz,
            validation_positions,
            validation_reference,
        )
        history["epoch"].append(epoch)
        history["pde_loss"].append(float(pde_loss))
        history["boundary_loss"].append(float(boundary_loss))
        history["profile_data_loss"].append(float(data_loss))
        history["validation_rel_l2"].append(validation_error)
        if validation_error < best_validation:
            best_validation = validation_error
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    data_batch_size = 1024
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1, pretrain_epochs + 1):
        model.train()
        optimizer.zero_grad()
        profile_data = torch.mean(
            (model(train_coordinates) - train_targets) ** 2
        )
        profile_data.backward()
        optimizer.step()
        if epoch % 50 == 0 or epoch == 1 or epoch == pretrain_epochs:
            validate(epoch, data_loss=profile_data.detach())

    if physics_epochs:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        for epoch in range(1, physics_epochs + 1):
            model.train()
            positions = rng.random(collocation_points).astype(np.float32)
            frequency_indices = rng.integers(
                0, len(train_norm), size=collocation_points
            )
            normalized_frequencies = train_norm[frequency_indices].astype(
                np.float32
            )
            coordinates = torch.as_tensor(
                np.column_stack((positions, normalized_frequencies)),
                dtype=torch.float32,
            )
            data_coordinates, data_targets = sample_profile_data(data_batch_size)
            optimizer.zero_grad()
            pde = _pde_loss(model, coordinates)
            boundary = _boundary_loss(model, train_norm)
            profile_data = torch.mean(
                (model(data_coordinates) - data_targets) ** 2
            )
            loss = (
                PDE_LOSS_WEIGHT * pde
                + BOUNDARY_LOSS_WEIGHT * boundary
                + PROFILE_DATA_LOSS_WEIGHT * profile_data
            )
            loss.backward()
            optimizer.step()
            if epoch % 50 == 0 or epoch == physics_epochs:
                validate(
                    pretrain_epochs + epoch,
                    pde.detach(),
                    boundary.detach(),
                    profile_data.detach(),
                )

    model.load_state_dict(best_state)
    return history, best_validation, best_epoch


def _save_reference_csv(path, frequencies_hz, positions_norm, profiles):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(
            (
                "frequency_hz",
                "position_norm",
                "voltage_real_v",
                "voltage_imag_v",
                "current_real_a",
                "current_imag_a",
                "source_real_v_per_m",
                "source_imag_v_per_m",
            )
        )
        for frequency_index, frequency in enumerate(frequencies_hz):
            source = distributed_source(positions_norm * LENGTH_M, frequency)
            for position_index, position in enumerate(positions_norm):
                voltage, current = profiles[frequency_index, position_index]
                writer.writerow(
                    (
                        f"{frequency:.6f}",
                        f"{position:.8f}",
                        f"{voltage.real:.12e}",
                        f"{voltage.imag:.12e}",
                        f"{current.real:.12e}",
                        f"{current.imag:.12e}",
                        f"{source[position_index].real:.12e}",
                        f"{source[position_index].imag:.12e}",
                    )
                )


def _save_profile_plot(path, frequency_hz, positions, reference, pinn, interpolation):
    labels = (
        ("V/Vscale real", 0),
        ("V/Vscale imaginary", 1),
        ("Zref I/Vscale real", 2),
        ("Zref I/Vscale imaginary", 3),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for axis, (label, component) in zip(axes.flat, labels):
        axis.plot(positions, reference[:, component], "ko-", label="ODE reference")
        axis.plot(positions, pinn[:, component], "r-", label="Forced-line PINN")
        axis.plot(
            positions,
            interpolation[:, component],
            "b--",
            label="Training-frequency interpolation",
        )
        axis.set_title(label)
        axis.set_xlabel("Normalized position, z/L")
        axis.grid(True, alpha=0.3)
    axes[0, 0].legend()
    figure.suptitle(
        f"Manufactured lossy-line source: held-out {frequency_hz / 1e9:.3f} GHz"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _save_training_plot(path, history):
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.semilogy(history["epoch"], history["pde_loss"], label="PDE loss")
    axis.semilogy(history["epoch"], history["boundary_loss"], label="Boundary loss")
    axis.semilogy(
        history["epoch"],
        history["profile_data_loss"],
        label="Training profile data loss",
    )
    axis.semilogy(
        history["epoch"],
        history["validation_rel_l2"],
        label="Validation profile relative L2",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss / relative error")
    axis.set_title("Forced lossy transmission-line PINN")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(output_dir, epochs=500, collocation_points=1024, width=64):
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    frequencies = np.linspace(
        FREQUENCY_MIN_HZ, FREQUENCY_MAX_HZ, 17, dtype=np.float64
    )
    train_frequencies, validation_frequencies, test_frequencies = frequency_split(
        frequencies
    )
    positions = np.linspace(0.0, 1.0, 101)
    profiles, reference_grid = _reference_grid(frequencies, positions)
    _save_reference_csv(
        data_dir / "forced_lossy_tl_reference.csv",
        frequencies,
        positions,
        profiles,
    )

    index = {frequency: i for i, frequency in enumerate(frequencies)}
    train_indices = np.array([index[f] for f in train_frequencies])
    validation_indices = np.array([index[f] for f in validation_frequencies])
    test_indices = np.array([index[f] for f in test_frequencies])
    model = ForcedLossyTLPINN(width=width)
    history, best_validation, best_epoch = train_model(
        model,
        train_frequencies,
        reference_grid[train_indices],
        positions,
        validation_frequencies,
        reference_grid[validation_indices],
        positions,
        pretrain_epochs=5000,
        physics_epochs=epochs,
        collocation_points=collocation_points,
    )
    test_reference = reference_grid[test_indices]
    test_pinn = _predict_grid(model, test_frequencies, positions)
    test_interpolation = _interpolate_profiles(
        train_frequencies,
        reference_grid[train_indices],
        test_frequencies,
    )

    pinn_voltage_error = _complex_relative_l2(test_pinn, test_reference, 0, 1)
    pinn_current_error = _complex_relative_l2(test_pinn, test_reference, 2, 3)
    interpolation_voltage_error = _complex_relative_l2(
        test_interpolation, test_reference, 0, 1
    )
    interpolation_current_error = _complex_relative_l2(
        test_interpolation, test_reference, 2, 3
    )
    validation_interpolation = _interpolate_profiles(
        train_frequencies,
        reference_grid[train_indices],
        validation_frequencies,
    )
    validation_pinn = _predict_grid(model, validation_frequencies, positions)
    validation_pinn_voltage_error = _complex_relative_l2(
        validation_pinn, reference_grid[validation_indices], 0, 1
    )
    validation_pinn_current_error = _complex_relative_l2(
        validation_pinn, reference_grid[validation_indices], 2, 3
    )
    validation_interpolation_voltage_error = _complex_relative_l2(
        validation_interpolation, reference_grid[validation_indices], 0, 1
    )
    validation_interpolation_current_error = _complex_relative_l2(
        validation_interpolation, reference_grid[validation_indices], 2, 3
    )
    test_coordinates = torch.as_tensor(
        np.column_stack(
            (
                np.tile(positions, len(test_frequencies)),
                np.repeat(
                    (test_frequencies - FREQUENCY_MIN_HZ)
                    / (FREQUENCY_MAX_HZ - FREQUENCY_MIN_HZ),
                    len(positions),
                ),
            )
        ),
        dtype=torch.float32,
    )
    test_pde_residual = float(_pde_loss(model, test_coordinates).detach())
    test_norm_frequencies = (
        test_frequencies - FREQUENCY_MIN_HZ
    ) / (FREQUENCY_MAX_HZ - FREQUENCY_MIN_HZ)
    test_boundary_residual = float(
        _boundary_loss(model, test_norm_frequencies).detach()
    )

    profile_results = {
        "pinn": {
            "voltage_complex_relative_l2": pinn_voltage_error,
            "current_complex_relative_l2": pinn_current_error,
        },
        "training_frequency_interpolation": {
            "voltage_complex_relative_l2": interpolation_voltage_error,
            "current_complex_relative_l2": interpolation_current_error,
        },
        "heldout_pde_residual_loss": test_pde_residual,
        "heldout_boundary_loss": test_boundary_residual,
    }
    validation_results = {
        "pinn": {
            "voltage_complex_relative_l2": validation_pinn_voltage_error,
            "current_complex_relative_l2": validation_pinn_current_error,
        },
        "training_frequency_interpolation": {
            "voltage_complex_relative_l2": validation_interpolation_voltage_error,
            "current_complex_relative_l2": validation_interpolation_current_error,
        },
    }
    metrics = {
        "description": (
            "Source-aware physics/data PINN for a manufactured distributed "
            "source on a lossy coaxial transmission line"
        ),
        "source_status": (
            "Manufactured Gaussian source with spatial phase; not derived from "
            "an incident-field coupling or OpenEMS radiated-cable simulation"
        ),
        "phasor_convention": "exp(+j*omega*t)",
        "line_model": (
            "dV/dz + (R'+j*omega*L')I = sV; "
            "dI/dz + (G'+j*omega*C')V = 0"
        ),
        "line_parameters": {
            "length_m": LENGTH_M,
            "epsilon_r": EPSILON_R,
            "inner_radius_m": INNER_RADIUS_M,
            "shield_inner_radius_m": SHIELD_INNER_RADIUS_M,
            "conductor_conductivity_s_per_m": COPPER_CONDUCTIVITY_S_M,
            "dielectric_loss_tangent": DIELECTRIC_LOSS_TANGENT,
            "source_impedance_ohm": SOURCE_IMPEDANCE_OHM,
            "load_impedance_ohm": LOAD_IMPEDANCE_OHM,
        },
        "frequency_split_hz": {
            "train": train_frequencies.tolist(),
            "validation": validation_frequencies.tolist(),
            "test": test_frequencies.tolist(),
        },
        "training": {
            "profile_pretrain_epochs": 5000,
            "physics_finetune_epochs": epochs,
            "collocation_points_per_epoch": collocation_points,
            "hidden_width": width,
            "pde_loss_weight": PDE_LOSS_WEIGHT,
            "boundary_loss_weight": BOUNDARY_LOSS_WEIGHT,
            "profile_data_loss_weight": PROFILE_DATA_LOSS_WEIGHT,
            "line_residual_scale": LINE_RESIDUAL_SCALE,
            "best_validation_mean_profile_relative_l2": best_validation,
            "best_epoch": best_epoch,
        },
        "validation_metrics": validation_results,
        "test_metrics": profile_results,
        "limitations": [
            "The distributed source is manufactured, not a validated radiated-IEMI coupling source.",
            "The coax line parameters use a smooth-conductor skin-effect estimate and assumed PTFE loss tangent.",
            "The ODE reference validates the line PINN, not the OpenEMS field-to-line coupling.",
            "No shield transfer impedance, exterior shield-current solution, or statistical angle ensemble is modeled.",
        ],
    }
    (output_dir / "forced_lossy_tl_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    _save_profile_plot(
        output_dir / "forced_lossy_tl_profiles_test.png",
        test_frequencies[1],
        positions,
        test_reference[1],
        test_pinn[1],
        test_interpolation[1],
    )
    _save_training_plot(
        output_dir / "forced_lossy_tl_training.png", history
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--collocation-points", type=int, default=1024)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/forced_lossy_tl"),
    )
    args = parser.parse_args()
    metrics = run(
        args.output_dir,
        epochs=args.epochs,
        collocation_points=args.collocation_points,
        width=args.width,
    )
    print(json.dumps(metrics["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
