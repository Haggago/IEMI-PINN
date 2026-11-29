#!/usr/bin/env python3
"""Fit and evaluate a coaxial TEM PINN against OpenEMS axial profiles."""

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


LIGHT_SPEED_M_S = 299_792_458.0


def frequency_split(frequencies):
    """Split complete frequency groups into train, validation, and test sets."""
    frequencies = np.asarray(frequencies)
    if frequencies.ndim != 1 or len(frequencies) < 8:
        raise ValueError("At least eight distinct frequencies are required")
    test_indices = np.arange(2, len(frequencies), 5)
    validation_indices = np.arange(4, len(frequencies), 5)
    held_out = np.union1d(test_indices, validation_indices)
    train_indices = np.setdiff1d(np.arange(len(frequencies)), held_out)
    if not len(test_indices) or not len(validation_indices) or len(train_indices) < 2:
        raise ValueError("Not enough frequency groups for train/validation/test")
    return (
        frequencies[train_indices],
        frequencies[validation_indices],
        frequencies[test_indices],
    )


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"No data rows found in {path}")
    return rows


def load_profile_grid(path):
    rows = _read_csv(path)
    required = {
        "frequency_hz",
        "position_norm",
        "voltage_norm_real",
        "voltage_norm_imag",
        "current_norm_real",
        "current_norm_imag",
    }
    if not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns {sorted(required)}")

    frequencies = np.unique([float(row["frequency_hz"]) for row in rows])
    positions = np.unique([float(row["position_norm"]) for row in rows])
    values = np.full((len(frequencies), len(positions), 4), np.nan, dtype=np.float64)
    frequency_index = {value: index for index, value in enumerate(frequencies)}
    position_index = {value: index for index, value in enumerate(positions)}
    for row in rows:
        frequency = float(row["frequency_hz"])
        position = float(row["position_norm"])
        values[frequency_index[frequency], position_index[position]] = [
            float(row["voltage_norm_real"]),
            float(row["voltage_norm_imag"]),
            float(row["current_norm_real"]),
            float(row["current_norm_imag"]),
        ]
    if not np.all(np.isfinite(values)):
        raise ValueError("Profile data must form a complete finite frequency-position grid")
    return frequencies, positions, values


def interpolate_profiles(train_frequencies, train_values, query_frequencies):
    result = np.empty(
        (len(query_frequencies), train_values.shape[1], train_values.shape[2]),
        dtype=np.float64,
    )
    for position_index in range(train_values.shape[1]):
        for component_index in range(train_values.shape[2]):
            result[:, position_index, component_index] = np.interp(
                query_frequencies,
                train_frequencies,
                train_values[:, position_index, component_index],
            )
    return result


def estimate_mesh_phase_factor(positions, values, frequencies_hz, length_m, epsilon_r):
    """Calibrate one effective propagation factor from training frequencies only."""
    candidates = np.linspace(0.95, 1.1, 801)
    best_factor = None
    best_error = float("inf")
    for factor in candidates:
        total_error = 0.0
        for frequency, profile in zip(frequencies_hz, values):
            phase = (
                2.0
                * np.pi
                * frequency
                * np.sqrt(epsilon_r)
                * length_m
                / LIGHT_SPEED_M_S
                * factor
                * positions
            )
            forward = np.exp(-1j * phase)
            reflected = np.exp(1j * phase)
            matrix = np.vstack(
                (
                    np.column_stack((forward, reflected)),
                    np.column_stack((forward, -reflected)),
                )
            )
            voltage = profile[:, 0] + 1j * profile[:, 1]
            current = profile[:, 2] + 1j * profile[:, 3]
            target = np.concatenate((voltage, current))
            coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
            error = np.linalg.norm(matrix @ coefficients - target) ** 2
            total_error += error / max(np.linalg.norm(target) ** 2, 1e-30)
        if total_error < best_error:
            best_error = total_error
            best_factor = factor
    return float(best_factor)


class CoaxPINN(nn.Module):
    """Neural frequency coefficients with an exact lossless TEM spatial solution."""

    def __init__(
        self,
        length_m,
        epsilon_r,
        frequency_min_hz,
        frequency_span_hz,
        mesh_phase_factor,
        width=32,
    ):
        super().__init__()
        self.length_m = length_m
        self.epsilon_r = epsilon_r
        self.frequency_min_hz = frequency_min_hz
        self.frequency_span_hz = frequency_span_hz
        self.mesh_phase_factor = mesh_phase_factor
        self.coefficient_network = nn.Sequential(
            nn.Linear(1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 4),
        )

    def propagation_factor(self, normalized_frequency):
        if normalized_frequency.ndim == 1:
            normalized_frequency = normalized_frequency[:, None]
        return torch.full_like(normalized_frequency[:, 0], self.mesh_phase_factor)

    def forward(self, coordinates):
        position = coordinates[:, 0]
        normalized_frequency = coordinates[:, 1:2]
        coefficients = self.coefficient_network(normalized_frequency)
        forward_real, forward_imag, reflected_real, reflected_imag = coefficients.unbind(
            dim=1
        )
        frequency_hz = (
            self.frequency_min_hz
            + normalized_frequency[:, 0] * self.frequency_span_hz
        )
        phase = (
            2.0
            * torch.pi
            * frequency_hz
            * np.sqrt(self.epsilon_r)
            * self.length_m
            / LIGHT_SPEED_M_S
            * position
            * self.mesh_phase_factor
        )
        cosine = torch.cos(phase)
        sine = torch.sin(phase)
        forward_wave_real = forward_real * cosine + forward_imag * sine
        forward_wave_imag = forward_imag * cosine - forward_real * sine
        reflected_wave_real = reflected_real * cosine - reflected_imag * sine
        reflected_wave_imag = reflected_imag * cosine + reflected_real * sine
        return torch.stack(
            (
                forward_wave_real + reflected_wave_real,
                forward_wave_imag + reflected_wave_imag,
                forward_wave_real - reflected_wave_real,
                forward_wave_imag - reflected_wave_imag,
            ),
            dim=1,
        )


def coax_pde_loss(model, coordinates, frequency_min_hz, frequency_span_hz, length_m, epsilon_r):
    """Dimensionless loss for the lossless coax TEM telegrapher equations."""
    coordinates = coordinates.detach().requires_grad_(True)
    fields = model(coordinates)
    derivatives = [
        torch.autograd.grad(
            fields[:, index].sum(),
            coordinates,
            create_graph=True,
            retain_graph=True,
        )[0][:, 0]
        for index in range(4)
    ]
    frequency_hz = frequency_min_hz + coordinates[:, 1] * frequency_span_hz
    theta = (
        2.0
        * torch.pi
        * frequency_hz
        * np.sqrt(epsilon_r)
        * length_m
        / LIGHT_SPEED_M_S
    )
    propagation_factor = getattr(model, "propagation_factor", None)
    if propagation_factor is not None:
        theta = theta * propagation_factor(coordinates[:, 1])
    voltage_real, voltage_imag, current_real, current_imag = fields.unbind(dim=1)
    voltage_real_s, voltage_imag_s, current_real_s, current_imag_s = derivatives
    residuals = (
        voltage_real_s - theta * current_imag,
        voltage_imag_s + theta * current_real,
        current_real_s - theta * voltage_imag,
        current_imag_s + theta * voltage_real,
    )
    scale = theta.clamp_min(1.0)
    return sum(torch.mean((residual / scale) ** 2) for residual in residuals)


def _coordinates(positions, frequencies, frequency_min_hz, frequency_span_hz):
    position_grid, frequency_grid = np.meshgrid(positions, frequencies)
    normalized_frequency = (frequency_grid - frequency_min_hz) / frequency_span_hz
    return np.column_stack((position_grid.ravel(), normalized_frequency.ravel()))


def _predict_grid(model, positions, frequencies, frequency_min_hz, frequency_span_hz):
    coordinates = _coordinates(
        positions, frequencies, frequency_min_hz, frequency_span_hz
    )
    with torch.no_grad():
        prediction = model(torch.as_tensor(coordinates, dtype=torch.float32)).numpy()
    return prediction.reshape(len(frequencies), len(positions), 4)


def _complex_relative_l2(prediction, reference):
    numerator = np.sum(np.abs(prediction - reference) ** 2)
    denominator = np.sum(np.abs(reference) ** 2)
    return float(np.sqrt(numerator / max(denominator, 1e-30)))


def _profile_metrics(prediction, reference):
    voltage_prediction = prediction[..., 0] + 1j * prediction[..., 1]
    voltage_reference = reference[..., 0] + 1j * reference[..., 1]
    current_prediction = prediction[..., 2] + 1j * prediction[..., 3]
    current_reference = reference[..., 2] + 1j * reference[..., 3]
    return {
        "voltage_complex_relative_l2": _complex_relative_l2(
            voltage_prediction, voltage_reference
        ),
        "current_complex_relative_l2": _complex_relative_l2(
            current_prediction, current_reference
        ),
        "voltage_complex_rmse": float(
            np.sqrt(np.mean(np.abs(voltage_prediction - voltage_reference) ** 2))
        ),
        "current_complex_rmse": float(
            np.sqrt(np.mean(np.abs(current_prediction - current_reference) ** 2))
        ),
    }


def _reconstruct_sparameters(values, positions, metadata):
    offset_norm = metadata["measurement_plane_offset_m"] / metadata["length_m"]
    first_index = int(np.argmin(np.abs(positions - offset_norm)))
    second_index = int(np.argmin(np.abs(positions - (1.0 - offset_norm))))
    if (
        abs(positions[first_index] - offset_norm) > 1e-8
        or abs(positions[second_index] - (1.0 - offset_norm)) > 1e-8
    ):
        raise ValueError("Profile grid must include both S-parameter reference planes")

    voltage = values[..., 0] + 1j * values[..., 1]
    current = values[..., 2] + 1j * values[..., 3]
    forward_first = (voltage[:, first_index] + current[:, first_index]) / 2.0
    backward_first = (voltage[:, first_index] - current[:, first_index]) / 2.0
    forward_second = (voltage[:, second_index] + current[:, second_index]) / 2.0
    return np.column_stack((backward_first / forward_first, forward_second))


def _load_response(path):
    rows = _read_csv(path)
    frequencies = np.array([float(row["frequency_hz"]) for row in rows])
    values = np.column_stack(
        (
            np.array([float(row["s11_real"]) for row in rows])
            + 1j * np.array([float(row["s11_imag"]) for row in rows]),
            np.array([float(row["s21_real"]) for row in rows])
            + 1j * np.array([float(row["s21_imag"]) for row in rows]),
        )
    )
    return frequencies, values


def _sparameter_metrics(prediction, reference):
    return {
        "s11_complex_relative_l2": _complex_relative_l2(
            prediction[:, 0], reference[:, 0]
        ),
        "s11_complex_rmse": float(
            np.sqrt(np.mean(np.abs(prediction[:, 0] - reference[:, 0]) ** 2))
        ),
        "s21_complex_relative_l2": _complex_relative_l2(
            prediction[:, 1], reference[:, 1]
        ),
        "s21_complex_rmse": float(
            np.sqrt(np.mean(np.abs(prediction[:, 1] - reference[:, 1]) ** 2))
        ),
    }


def _plot_profiles(output_dir, frequency, positions, actual, interpolated, predicted):
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    frequency_ghz = frequency / 1e9
    components = (
        (0, "Voltage real", "Re(V/Vinc)"),
        (1, "Voltage imaginary", "Im(V/Vinc)"),
        (2, "Current real", "Re(Z0 I/Vinc)"),
        (3, "Current imaginary", "Im(Z0 I/Vinc)"),
    )
    for axis, (component, title, ylabel) in zip(axes.flat, components):
        axis.plot(positions, actual[:, component], "ko", label="OpenEMS")
        axis.plot(
            positions,
            predicted[:, component],
            color="#d62728",
            label="Coax PINN",
        )
        axis.plot(
            positions,
            interpolated[:, component],
            "b--",
            marker="x",
            label="Linear frequency interpolation",
        )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
    for axis in axes[-1, :]:
        axis.set_xlabel("Normalized axial position, z/L")
    axes[0, 0].legend()
    figure.suptitle(f"Withheld-frequency coax profiles at {frequency_ghz:.3f} GHz")
    figure.tight_layout()
    figure.savefig(output_dir / "coax_pinn_profile_test.png", dpi=180)
    plt.close(figure)


def _plot_sparameters(
    output_dir, response_frequencies, response_values, test_frequencies, pinn, baseline
):
    frequency_ghz = response_frequencies / 1e9
    test_frequency_ghz = test_frequencies / 1e9
    figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(
        frequency_ghz,
        20 * np.log10(np.maximum(np.abs(response_values[:, 0]), 1e-15)),
        "ko-",
        label="OpenEMS $S_{11}$",
    )
    axes[0].plot(
        test_frequency_ghz,
        20 * np.log10(np.maximum(np.abs(pinn[:, 0]), 1e-15)),
        "r^",
        label="PINN reconstructed",
    )
    axes[0].plot(
        test_frequency_ghz,
        20 * np.log10(np.maximum(np.abs(baseline[:, 0]), 1e-15)),
        "bx",
        label="Interpolated profile",
    )
    axes[0].set_ylabel("$|S_{11}|$ (dB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    phase = np.unwrap(np.angle(response_values[:, 1])) * 180.0 / np.pi
    response_indices = np.searchsorted(response_frequencies, test_frequencies)
    test_reference_s21 = response_values[response_indices, 1]
    pinn_phase = phase[response_indices] + np.angle(
        pinn[:, 1] / test_reference_s21, deg=True
    )
    baseline_phase = phase[response_indices] + np.angle(
        baseline[:, 1] / test_reference_s21, deg=True
    )
    axes[1].plot(frequency_ghz, phase, "ko-", label="OpenEMS $S_{21}$ phase")
    axes[1].plot(
        test_frequency_ghz,
        pinn_phase,
        "r^",
        label="PINN reconstructed",
    )
    axes[1].plot(
        test_frequency_ghz,
        baseline_phase,
        "bx",
        label="Interpolated profile",
    )
    axes[1].set_xlabel("Frequency (GHz)")
    axes[1].set_ylabel("$S_{21}$ phase (degrees)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.suptitle("Withheld-frequency S-parameters reconstructed from V/I profiles")
    figure.tight_layout()
    figure.savefig(output_dir / "coax_pinn_sparameters_test.png", dpi=180)
    plt.close(figure)


def _plot_training(output_dir, history):
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.semilogy(history["epoch"], history["data_loss"], label="Training profile loss")
    axis.semilogy(
        history["epoch"],
        history["pde_loss"],
        label="TEM residual (hard constraint)",
    )
    axis.semilogy(history["epoch"], history["validation_loss"], label="Validation profile loss")
    axis.set(xlabel="Epoch", ylabel="Mean squared loss", title="Coax PINN training")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "coax_pinn_training.png", dpi=180)
    plt.close(figure)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)

    profile_path = Path(args.input)
    metadata_path = profile_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frequencies, positions, values = load_profile_grid(profile_path)
    train_frequencies, validation_frequencies, test_frequencies = frequency_split(
        frequencies
    )
    response_frequencies, response_values = _load_response(Path(args.response))
    if not np.allclose(frequencies, response_frequencies, rtol=0.0, atol=1e-3):
        raise ValueError("Profile and S-parameter files must contain matching frequencies")

    indices = {frequency: index for index, frequency in enumerate(frequencies)}
    train_indices = np.array([indices[frequency] for frequency in train_frequencies])
    validation_indices = np.array(
        [indices[frequency] for frequency in validation_frequencies]
    )
    test_indices = np.array([indices[frequency] for frequency in test_frequencies])
    frequency_min_hz = float(frequencies[0])
    frequency_span_hz = float(frequencies[-1] - frequencies[0])
    if frequency_span_hz <= 0:
        raise ValueError("At least two distinct frequencies are required")

    train_coordinates = _coordinates(
        positions, train_frequencies, frequency_min_hz, frequency_span_hz
    )
    train_targets = values[train_indices].reshape(-1, 4)
    validation_coordinates = _coordinates(
        positions, validation_frequencies, frequency_min_hz, frequency_span_hz
    )
    validation_targets = values[validation_indices].reshape(-1, 4)
    train_x = torch.as_tensor(train_coordinates, dtype=torch.float32)
    train_y = torch.as_tensor(train_targets, dtype=torch.float32)
    validation_x = torch.as_tensor(validation_coordinates, dtype=torch.float32)
    validation_y = torch.as_tensor(validation_targets, dtype=torch.float32)
    mesh_phase_factor = estimate_mesh_phase_factor(
        positions,
        values[train_indices],
        train_frequencies,
        metadata["length_m"],
        metadata["epsilon_r"],
    )
    model = CoaxPINN(
        metadata["length_m"],
        metadata["epsilon_r"],
        frequency_min_hz,
        frequency_span_hz,
        mesh_phase_factor,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = {"epoch": [], "data_loss": [], "pde_loss": [], "validation_loss": []}
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_evaluations = 0
    evaluation_interval = 25
    collocation_count = 256
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        data_prediction = model(train_x)
        data_loss = torch.mean((data_prediction - train_y) ** 2)
        data_loss.backward()
        optimizer.step()

        if epoch % evaluation_interval == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                validation_prediction = model(validation_x)
                validation_loss = torch.mean((validation_prediction - validation_y) ** 2)
            collocation = torch.stack(
                (torch.rand(collocation_count), torch.rand(collocation_count)), dim=1
            )
            pde_loss = coax_pde_loss(
                model,
                collocation,
                frequency_min_hz,
                frequency_span_hz,
                metadata["length_m"],
                metadata["epsilon_r"],
            )
            validation_value = float(validation_loss)
            history["epoch"].append(epoch)
            history["data_loss"].append(float(data_loss.detach()))
            history["pde_loss"].append(float(pde_loss.detach()))
            history["validation_loss"].append(validation_value)
            if validation_value < best_loss:
                best_loss = validation_value
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                stale_evaluations = 0
            else:
                stale_evaluations += 1
                if stale_evaluations >= args.patience:
                    break

    if best_state is None:
        raise RuntimeError("PINN training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    test_prediction = _predict_grid(
        model, positions, test_frequencies, frequency_min_hz, frequency_span_hz
    )
    interpolated_test = interpolate_profiles(
        train_frequencies, values[train_indices], test_frequencies
    )
    actual_test = values[test_indices]
    test_metrics = {
        "pinn_profiles": _profile_metrics(test_prediction, actual_test),
        "frequency_interpolation_profiles": _profile_metrics(
            interpolated_test, actual_test
        ),
    }

    predicted_sparameters = _reconstruct_sparameters(
        test_prediction, positions, metadata
    )
    interpolated_sparameters = _reconstruct_sparameters(
        interpolated_test, positions, metadata
    )
    actual_sparameters = response_values[test_indices]
    test_metrics["pinn_reconstructed_sparameters"] = _sparameter_metrics(
        predicted_sparameters, actual_sparameters
    )
    test_metrics["frequency_interpolation_sparameters"] = _sparameter_metrics(
        interpolated_sparameters, actual_sparameters
    )

    exact_reconstruction = _reconstruct_sparameters(values, positions, metadata)
    test_metrics["profile_to_openems_sparameter_consistency"] = _sparameter_metrics(
        exact_reconstruction[test_indices], actual_sparameters
    )
    results = {
        "description": "Frequency-grouped coaxial TEM PINN evaluation against OpenEMS",
        "profile_csv": str(profile_path),
        "response_csv": str(args.response),
        "frequency_split_hz": {
            "train": train_frequencies.tolist(),
            "validation": validation_frequencies.tolist(),
            "test": test_frequencies.tolist(),
        },
        "best_epoch": best_epoch,
        "epochs_run": history["epoch"][-1],
        "pde_enforcement": (
            "Hard-constrained by the forward/reflected TEM solution using a "
            "train-only calibrated propagation factor"
        ),
        "mesh_phase_factor_train": mesh_phase_factor,
        "pde": (
            "d(V/Vinc)/d(z/L) = -j beta_eff L (Z0 I/Vinc); "
            "d(Z0 I/Vinc)/d(z/L) = -j beta_eff L (V/Vinc)"
        ),
        "test_metrics": test_metrics,
        "training_history": history,
        "limitations": [
            "The PINN fits OpenEMS profiles using a hard-constrained lossless TEM solution.",
            "Validation and test sets are withheld by complete frequency, not by spatial station.",
            "Linear frequency interpolation is a baseline using only training-frequency profiles.",
            "Predictions apply to the simulated lossless PEC/PTFE coax and its Gaussian-source/PML boundary setup.",
            "The profiles are interior port-monitor data, not a full-volume field solution.",
        ],
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "coax_pinn_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    middle_test_index = len(test_frequencies) // 2
    frequency_index = test_indices[middle_test_index]
    all_frequency_prediction = _predict_grid(
        model, positions, [frequencies[frequency_index]], frequency_min_hz, frequency_span_hz
    )[0]
    _plot_profiles(
        output_dir,
        frequencies[frequency_index],
        positions,
        values[frequency_index],
        interpolate_profiles(
            train_frequencies,
            values[train_indices],
            [frequencies[frequency_index]],
        )[0],
        all_frequency_prediction,
    )
    _plot_sparameters(
        output_dir,
        response_frequencies,
        response_values,
        test_frequencies,
        predicted_sparameters,
        interpolated_sparameters,
    )
    _plot_training(output_dir, history)

    print(f"Metrics: {metrics_path}")
    print(f"Best epoch: {best_epoch} / {history['epoch'][-1]}")
    print(f"Withheld test frequencies (GHz): {(test_frequencies / 1e9).tolist()}")
    print(json.dumps(test_metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/openems_coax_profiles.csv"))
    parser.add_argument("--response", type=Path, default=Path("data/openems_coax_response.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/openems_coax_pinn"))
    parser.add_argument("--epochs", type=int, default=1800)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.epochs < 25 or args.learning_rate <= 0:
        parser.error("epochs must be >=25 and learning rate >0")
    if args.patience < 1:
        parser.error("--patience must be positive")
    train(args)


if __name__ == "__main__":
    main()
