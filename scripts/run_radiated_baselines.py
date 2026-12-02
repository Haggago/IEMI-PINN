#!/usr/bin/env python3
"""Run validation-only, grouped baselines for the reduced radiated PINN."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import resource
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import scipy.interpolate
import torch

from iemi_pinn.field_to_line import C0, WireOverGround
from iemi_pinn.radiated_experiments import ExperimentRadiatedWirePINN
from iemi_pinn.radiated_pinn import (
    FREQUENCY_SCALE_HZ,
    LENGTH_SCALE_M,
    REFERENCE_IMPEDANCE_OHM,
    RadiatedWirePINN,
    boundary_residuals,
    build_case_features,
    build_profile_targets,
    telegrapher_residuals,
)

ANGLE_CASES_DEG = (
    (15.0, 0.0, 45.0),
    (30.0, 90.0, 90.0),
    (60.0, 0.0, 90.0),
    (75.0, 90.0, 45.0),
    (30.0, 0.0, 135.0),
    (60.0, 90.0, 45.0),
)
VALIDATION_FREQUENCY_INDICES = (3, 8, 13, 18)
TEST_FREQUENCY_INDICES = (1, 6, 11, 16)
FREQUENCY_POINTS = 21
PROFILE_POINTS = 33
WIDTH = 64
HIDDEN_LAYERS = 4
PHASE_RAMP_FRACTION = 0.5
ABLATION_VARIANTS = (
    "fourier_frequency",
    "fourier_spatial",
    "multiscale",
    "siren",
    "zscore",
    "channel_standardized_loss",
    "pcgrad_pde",
    "pcgrad_boundary",
    "progressive_physics",
    "adaptive_pde",
    "adaptive_collocation",
)


def _git_metadata(root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"commit": commit, "working_tree_status": status}


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not-installed"


def _build_profiles(
    line: WireOverGround,
    frequencies: np.ndarray,
    positions: np.ndarray,
    frequency_indices: tuple[int, ...],
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    profiles = {}
    for angle_index, angles_deg in enumerate(ANGLE_CASES_DEG):
        angles_rad = tuple(np.deg2rad(angles_deg))
        for frequency_index in frequency_indices:
            frequency_hz = float(frequencies[frequency_index])
            features = build_case_features(
                positions, frequency_hz, *angles_rad, model=line
            )
            targets = build_profile_targets(
                frequency_hz,
                *angles_rad,
                position_norm=positions,
                model=line,
            )
            profiles[(angle_index, frequency_index)] = (features, targets)
    return profiles


def _stack_profiles(
    profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    angle_indices: tuple[int, ...],
    frequency_indices: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    features, targets, metadata = [], [], []
    for angle_index in angle_indices:
        for frequency_index in frequency_indices:
            profile_features, profile_targets = profiles[
                (angle_index, frequency_index)
            ]
            features.append(profile_features)
            targets.append(profile_targets)
            metadata.append(
                {
                    "angle_case_deg": ",".join(
                        str(int(x)) for x in ANGLE_CASES_DEG[angle_index]
                    ),
                    "frequency_hz": float(profile_features[0, 1])
                    * FREQUENCY_SCALE_HZ,
                    "angle_index": angle_index,
                    "frequency_index": frequency_index,
                }
            )
    return np.concatenate(features), np.concatenate(targets), metadata


def _complex_outputs(features: np.ndarray, outputs: np.ndarray):
    position = features[:, 0]
    frequency = features[:, 1] * FREQUENCY_SCALE_HZ
    length = features[:, 15] * LENGTH_SCALE_M
    phase = (
        features[:, 2]
        * 2.0
        * np.pi
        * frequency
        * length
        / C0
        * position
    )
    scattered_voltage = outputs[:, 0] + 1j * outputs[:, 1]
    current = outputs[:, 2] + 1j * outputs[:, 3]
    external_voltage = features[:, 5] + 1j * features[:, 6]
    voltage = scattered_voltage + external_voltage * np.exp(-1j * phase)
    return voltage, current


def _relative_l2(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = np.linalg.norm(target)
    if denominator <= np.finfo(float).tiny:
        return 0.0 if np.linalg.norm(prediction) == 0.0 else float("inf")
    return float(np.linalg.norm(prediction - target) / denominator)


def _component_metrics(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    reference_magnitude = np.abs(target)
    prediction_magnitude = np.abs(prediction)
    threshold = max(
        1e-12,
        0.05 * float(np.max(reference_magnitude, initial=0.0)),
    )
    phase_mask = reference_magnitude >= threshold
    phase_difference = np.angle(prediction * np.conj(target))
    phase_rmse = (
        float(np.sqrt(np.mean(phase_difference[phase_mask] ** 2)))
        if np.any(phase_mask)
        else float("nan")
    )
    return {
        "complex_relative_l2": _relative_l2(prediction, target),
        "magnitude_relative_l2": _relative_l2(
            prediction_magnitude, reference_magnitude
        ),
        "phase_rmse_deg": float(np.rad2deg(phase_rmse)),
        "phase_valid_fraction": float(np.mean(phase_mask)),
    }


def _profile_metrics(
    features: np.ndarray, targets: np.ndarray, predictions: np.ndarray
) -> dict[str, Any]:
    reference_voltage, reference_current = _complex_outputs(features, targets)
    predicted_voltage, predicted_current = _complex_outputs(
        features, predictions
    )
    voltage_metrics = _component_metrics(predicted_voltage, reference_voltage)
    current_metrics = _component_metrics(predicted_current, reference_current)
    return {
        "voltage": voltage_metrics,
        "current": current_metrics,
        "mean_complex_relative_l2": 0.5
        * (
            voltage_metrics["complex_relative_l2"]
            + current_metrics["complex_relative_l2"]
        ),
    }


def _validation_records(
    features: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    profile_metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records = []
    for index, metadata in enumerate(profile_metadata):
        start = index * PROFILE_POINTS
        stop = start + PROFILE_POINTS
        result = _profile_metrics(
            features[start:stop],
            targets[start:stop],
            predictions[start:stop],
        )
        records.append(
            {
                "angle_case_deg": metadata["angle_case_deg"],
                "frequency_hz": metadata["frequency_hz"],
                **result,
            }
        )
    return records


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(component: str, metric: str) -> float:
        return float(
            np.mean([row[component][metric] for row in records])
        )

    return {
        "profile_count": len(records),
        "macro_mean_profile_relative_l2": float(
            np.mean([row["mean_complex_relative_l2"] for row in records])
        ),
        "voltage_macro_mean": {
            metric: mean("voltage", metric)
            for metric in (
                "complex_relative_l2",
                "magnitude_relative_l2",
                "phase_rmse_deg",
            )
        },
        "current_macro_mean": {
            metric: mean("current", metric)
            for metric in (
                "complex_relative_l2",
                "magnitude_relative_l2",
                "phase_rmse_deg",
            )
        },
    }


def _numpy_pde_residuals(
    profile_features: np.ndarray, predictions: np.ndarray
) -> np.ndarray:
    coordinate = profile_features[:, 0]
    derivatives = np.column_stack(
        [
            np.gradient(
                predictions[:, column],
                coordinate,
                edge_order=2,
            )
            for column in range(4)
        ]
    )
    phase = (
        profile_features[:, 2]
        * 2.0
        * np.pi
        * (profile_features[:, 1] * FREQUENCY_SCALE_HZ)
        * (profile_features[:, 15] * LENGTH_SCALE_M)
    )
    source = profile_features[:, 3] + 1j * profile_features[:, 4]
    forcing = source * np.exp(-1j * phase * coordinate)
    voltage = predictions[:, 0] + 1j * predictions[:, 1]
    current = predictions[:, 2] + 1j * predictions[:, 3]
    d_voltage = derivatives[:, 0] + 1j * derivatives[:, 1]
    d_current = derivatives[:, 2] + 1j * derivatives[:, 3]
    resistance = profile_features[:, 11]
    reactance = profile_features[:, 12]
    conductance = profile_features[:, 13]
    susceptance = profile_features[:, 14]
    residual_voltage = (
        d_voltage + (resistance + 1j * reactance) * current - forcing
    )
    residual_current = (
        d_current + (conductance + 1j * susceptance) * voltage
    )
    return np.column_stack(
        (
            residual_voltage.real,
            residual_voltage.imag,
            residual_current.real,
            residual_current.imag,
        )
    )


def _numpy_boundary_residuals(
    features: np.ndarray, predictions: np.ndarray
) -> np.ndarray:
    left_voltage, left_current = _complex_outputs(
        features[:1], predictions[:1]
    )
    right_voltage, right_current = _complex_outputs(
        features[-1:], predictions[-1:]
    )
    left_impedance = features[0, 7] + 1j * features[0, 8]
    right_impedance = features[-1, 9] + 1j * features[-1, 10]
    left_residual = left_voltage[0] + left_impedance * left_current[0]
    right_residual = right_voltage[0] - right_impedance * right_current[0]
    return np.asarray(
        [
            left_residual.real,
            left_residual.imag,
            right_residual.real,
            right_residual.imag,
        ]
    )


def _residual_metrics(
    features: np.ndarray,
    predictions: np.ndarray,
    profile_metadata: list[dict[str, Any]],
) -> dict[str, float]:
    residual_groups = []
    boundary_groups = []
    for index in range(len(profile_metadata)):
        start = index * PROFILE_POINTS
        stop = start + PROFILE_POINTS
        residual_groups.append(
            _numpy_pde_residuals(
                features[start:stop], predictions[start:stop]
            )
        )
        boundary_groups.append(
            _numpy_boundary_residuals(
                features[start:stop], predictions[start:stop]
            )
        )
    residuals = np.concatenate(residual_groups)
    boundary = np.concatenate(boundary_groups)
    row_rms = np.sqrt(np.mean(residuals**2, axis=1))
    return {
        "pde_residual_mse": float(np.mean(residuals**2)),
        "pde_row_rms_p95": float(np.quantile(row_rms, 0.95)),
        "pde_row_rms_max": float(np.max(row_rms)),
        "boundary_residual_mse": float(np.mean(boundary**2)),
        "boundary_residual_rms": float(np.sqrt(np.mean(boundary**2))),
        "pde_derivative_method": "second_order_finite_difference",
    }


def _gradient_norm(
    gradients: tuple[torch.Tensor | None, ...]
) -> torch.Tensor:
    return torch.sqrt(
        sum(
            gradient.detach().square().sum()
            for gradient in gradients
            if gradient is not None
        )
    )


def _gradient_cosine(
    first: tuple[torch.Tensor | None, ...],
    second: tuple[torch.Tensor | None, ...],
) -> torch.Tensor:
    dot = torch.zeros((), dtype=torch.float32)
    first_norm = torch.zeros((), dtype=torch.float32)
    second_norm = torch.zeros((), dtype=torch.float32)
    for first_gradient, second_gradient in zip(first, second):
        if first_gradient is None or second_gradient is None:
            continue
        first_value = first_gradient.detach()
        second_value = second_gradient.detach()
        dot += torch.sum(first_value * second_value)
        first_norm += torch.sum(first_value.square())
        second_norm += torch.sum(second_value.square())
    return dot / torch.sqrt(first_norm * second_norm).clamp_min(1e-20)


def _project_conflicting_gradient(
    gradient: tuple[torch.Tensor | None, ...],
    reference: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, ...]:
    dot = torch.zeros((), dtype=torch.float32)
    reference_norm = torch.zeros((), dtype=torch.float32)
    for value, reference_value in zip(gradient, reference):
        if value is None or reference_value is None:
            continue
        dot += torch.sum(value.detach() * reference_value.detach())
        reference_norm += torch.sum(reference_value.detach().square())
    if dot >= 0.0 or reference_norm <= 1e-20:
        return gradient
    coefficient = dot / reference_norm
    return tuple(
        None
        if value is None
        else value - coefficient * reference_value
        if reference_value is not None
        else value
        for value, reference_value in zip(gradient, reference)
    )


def _assign_combined_gradients(
    model: torch.nn.Module,
    gradient_sets: tuple[tuple[torch.Tensor | None, ...], ...],
) -> None:
    for parameter_index, parameter in enumerate(model.parameters()):
        contributions = [
            gradients[parameter_index]
            for gradients in gradient_sets
            if gradients[parameter_index] is not None
        ]
        parameter.grad = (
            torch.stack(contributions).sum(dim=0)
            if contributions
            else None
        )


def _make_collocation(
    model: torch.nn.Module,
    batch_x: torch.Tensor,
    adaptive: bool,
) -> torch.Tensor:
    if not adaptive:
        collocation = batch_x.detach().clone()
        collocation[:, 0] = torch.rand(len(collocation))
        return collocation
    candidate_count = min(4 * len(batch_x), 4096)
    candidate_indices = torch.randint(len(batch_x), (candidate_count,))
    candidates = batch_x[candidate_indices].detach().clone()
    candidates[:, 0] = torch.rand(candidate_count)
    candidate_residuals = telegrapher_residuals(model, candidates)
    scores = candidate_residuals.detach().square().mean(dim=1)
    selected = torch.topk(
        scores, k=min(len(batch_x), candidate_count), largest=True
    ).indices
    return candidates[selected].detach()


def _evaluate_predictions(
    method: str,
    features: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    metadata: list[dict[str, Any]],
    inference_seconds: float,
) -> dict[str, Any]:
    if not np.all(np.isfinite(predictions)):
        raise FloatingPointError(f"{method} produced non-finite predictions")
    per_profile = _validation_records(
        features, targets, predictions, metadata
    )
    return {
        "method": method,
        "split": "validation_frequency_groups_only",
        "aggregate": _aggregate_records(per_profile),
        "per_profile": per_profile,
        "residuals": _residual_metrics(
            features, predictions, metadata
        ),
        "inference_seconds_per_pass": inference_seconds,
        "inference_seconds_per_profile": (
            inference_seconds / len(metadata)
        ),
    }


def _predict(model: RadiatedWirePINN, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(features)).cpu().numpy()


def _time_prediction(
    model: RadiatedWirePINN, features: np.ndarray, repeats: int = 5
) -> tuple[np.ndarray, float]:
    _predict(model, features)
    start = time.perf_counter()
    predictions = None
    for _ in range(repeats):
        predictions = _predict(model, features)
    elapsed = (time.perf_counter() - start) / repeats
    assert predictions is not None
    return predictions, elapsed


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    fields = (
        "angle_case_deg",
        "frequency_hz",
        "voltage_complex_relative_l2",
        "voltage_magnitude_relative_l2",
        "voltage_phase_rmse_deg",
        "voltage_phase_valid_fraction",
        "current_complex_relative_l2",
        "current_magnitude_relative_l2",
        "current_phase_rmse_deg",
        "current_phase_valid_fraction",
        "mean_complex_relative_l2",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    "angle_case_deg": row["angle_case_deg"],
                    "frequency_hz": row["frequency_hz"],
                    "voltage_complex_relative_l2": row["voltage"][
                        "complex_relative_l2"
                    ],
                    "voltage_magnitude_relative_l2": row["voltage"][
                        "magnitude_relative_l2"
                    ],
                    "voltage_phase_rmse_deg": row["voltage"][
                        "phase_rmse_deg"
                    ],
                    "voltage_phase_valid_fraction": row["voltage"][
                        "phase_valid_fraction"
                    ],
                    "current_complex_relative_l2": row["current"][
                        "complex_relative_l2"
                    ],
                    "current_magnitude_relative_l2": row["current"][
                        "magnitude_relative_l2"
                    ],
                    "current_phase_rmse_deg": row["current"][
                        "phase_rmse_deg"
                    ],
                    "current_phase_valid_fraction": row["current"][
                        "phase_valid_fraction"
                    ],
                    "mean_complex_relative_l2": row[
                        "mean_complex_relative_l2"
                    ],
                }
            )


def _interpolation_predictions(
    profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    frequencies: np.ndarray,
    training_indices: tuple[int, ...],
    validation_indices: tuple[int, ...],
    kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    validation_features, validation_targets, metadata = [], [], []
    validation_predictions = []
    training_frequencies = frequencies[list(training_indices)]
    validation_frequencies = frequencies[list(validation_indices)]
    for angle_index, angles_deg in enumerate(ANGLE_CASES_DEG):
        train_targets = np.stack(
            [
                profiles[(angle_index, index)][1]
                for index in training_indices
            ]
        )
        if kind == "linear":
            interpolator = scipy.interpolate.interp1d(
                training_frequencies,
                train_targets,
                axis=0,
                kind="linear",
                bounds_error=True,
            )
        elif kind == "cubic":
            interpolator = scipy.interpolate.CubicSpline(
                training_frequencies,
                train_targets,
                axis=0,
                bc_type="not-a-knot",
                extrapolate=False,
            )
        else:
            raise ValueError(f"Unknown interpolation kind: {kind}")
        predictions = interpolator(validation_frequencies)
        for local_index, frequency_index in enumerate(validation_indices):
            profile_features, targets = profiles[
                (angle_index, frequency_index)
            ]
            validation_features.append(profile_features)
            validation_targets.append(targets)
            validation_predictions.append(predictions[local_index])
            metadata.append(
                {
                    "angle_case_deg": ",".join(
                        str(int(x)) for x in angles_deg
                    ),
                    "frequency_hz": float(frequencies[frequency_index]),
                    "angle_index": angle_index,
                    "frequency_index": frequency_index,
                }
            )
    return (
        np.concatenate(validation_features),
        np.concatenate(validation_targets),
        np.concatenate(validation_predictions),
        metadata,
    )


def _run_interpolation_baselines(
    output_dir: Path,
    profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    frequencies: np.ndarray,
    training_indices: tuple[int, ...],
    validation_indices: tuple[int, ...],
) -> None:
    for kind in ("linear", "cubic"):
        start = time.perf_counter()
        features, targets, predictions, metadata = _interpolation_predictions(
            profiles,
            frequencies,
            training_indices,
            validation_indices,
            kind,
        )
        elapsed = time.perf_counter() - start
        result = _evaluate_predictions(
            kind,
            features,
            targets,
            predictions,
            metadata,
            inference_seconds=elapsed,
        )
        result["interpolation_seconds_including_construction"] = elapsed
        result["interpolation_definition"] = (
            "Frequency interpolation of the four normalized real output "
            "channels, separately at each angle and position."
        )
        result["cubic_edge_policy"] = (
            "not-a-knot cubic spline; validation points are interpolated "
            "inside the training-frequency range."
            if kind == "cubic"
            else None
        )
        method_dir = output_dir / f"interpolation_{kind}"
        method_dir.mkdir(parents=True, exist_ok=True)
        (method_dir / "validation_metrics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        _write_records(method_dir / "per_profile_validation.csv", result["per_profile"])


def _evaluate_saved_checkpoints(
    output_dir: Path,
    train_profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    validation_profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    training_indices: tuple[int, ...],
    validation_indices: tuple[int, ...],
) -> None:
    root = Path(__file__).resolve().parents[1]
    checkpoints = {
        "existing_pretraining": root
        / "outputs/radiated_source_pinn_phase_comparison/"
        / "radiated_source_pinn_pretraining.pt",
        "existing_physics_finetuned": root
        / "outputs/radiated_source_pinn_phase_comparison/"
        / "radiated_source_pinn_physics_finetuned.pt",
    }
    val_x, val_y, val_meta = _stack_profiles(
        validation_profiles,
        tuple(range(len(ANGLE_CASES_DEG))),
        validation_indices,
    )
    for name, checkpoint in checkpoints.items():
        model = RadiatedWirePINN(width=WIDTH, hidden_layers=HIDDEN_LAYERS)
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        predictions, inference_seconds = _time_prediction(model, val_x)
        result = _evaluate_predictions(
            name,
            val_x,
            val_y,
            predictions,
            val_meta,
            inference_seconds,
        )
        result["checkpoint"] = str(checkpoint.relative_to(root))
        method_dir = output_dir / name
        method_dir.mkdir(parents=True, exist_ok=True)
        (method_dir / "validation_metrics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        _write_records(method_dir / "per_profile_validation.csv", result["per_profile"])


def _train_neural_baseline(
    output_dir: Path,
    mode: str,
    seed: int,
    args: argparse.Namespace,
    frequencies: np.ndarray,
    train_profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    validation_profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    training_indices: tuple[int, ...],
    validation_indices: tuple[int, ...],
    git_metadata: dict[str, Any],
    variant: str = "baseline",
) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_x, train_y, _ = _stack_profiles(
        train_profiles, tuple(range(len(ANGLE_CASES_DEG))), training_indices
    )
    val_x, val_y, val_metadata = _stack_profiles(
        validation_profiles,
        tuple(range(len(ANGLE_CASES_DEG))),
        validation_indices,
    )
    boundary_rows = []
    for angle_index in range(len(ANGLE_CASES_DEG)):
        for frequency_index in training_indices:
            boundary_rows.append(
                train_profiles[(angle_index, frequency_index)][0][[0]]
            )
    boundary_x = np.concatenate(boundary_rows)

    if variant in {
        "fourier_frequency",
        "fourier_spatial",
        "multiscale",
        "siren",
        "zscore",
    }:
        model = ExperimentRadiatedWirePINN(
            variant,
            train_x,
            width=WIDTH,
            hidden_layers=HIDDEN_LAYERS,
        )
    else:
        model = RadiatedWirePINN(width=WIDTH, hidden_layers=HIDDEN_LAYERS)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_x_tensor = torch.from_numpy(train_x)
    train_y_tensor = torch.from_numpy(train_y)
    boundary_tensor = torch.from_numpy(boundary_x)
    channel_scales = torch.from_numpy(
        np.maximum(train_y.std(axis=0), 1e-8).astype(np.float32)
    )
    rng = np.random.default_rng(seed)
    half_epochs = args.epochs // 2
    best_validation = float("inf")
    best_epoch = 0
    best_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    history = []
    training_start = time.perf_counter()
    adaptive_pde_weight = args.pde_weight
    weighted_pde_history = []

    for epoch in range(args.epochs):
        if epoch == half_epochs:
            for group in optimizer.param_groups:
                group["lr"] = args.physics_learning_rate
        model.train()
        batch_indices = rng.integers(
            0, len(train_x_tensor), size=min(args.batch_size, len(train_x_tensor))
        )
        batch_x = train_x_tensor[batch_indices]
        batch_y = train_y_tensor[batch_indices]
        optimizer.zero_grad()
        prediction = model(batch_x)
        if variant == "channel_standardized_loss":
            data_loss = torch.mean(
                ((prediction - batch_y) / channel_scales) ** 2
            )
        else:
            data_loss = torch.mean((prediction - batch_y) ** 2)
        if not torch.isfinite(data_loss):
            raise FloatingPointError(
                f"Non-finite data loss at epoch {epoch + 1}"
            )
        pde_loss = torch.zeros((), dtype=torch.float32)
        bc_loss = torch.zeros((), dtype=torch.float32)
        effective_pde_weight = 0.0
        effective_boundary_weight = 0.0
        physics_active = (
            mode in {"pinn", "ablation"} and epoch >= half_epochs
        )
        if physics_active:
            collocation = _make_collocation(
                model,
                batch_x,
                adaptive=variant == "adaptive_collocation",
            )
            pde_loss = telegrapher_residuals(model, collocation).square().mean()
            bc_loss = boundary_residuals(model, boundary_tensor).square().mean()
            if not torch.isfinite(pde_loss) or not torch.isfinite(bc_loss):
                raise FloatingPointError(
                    f"Non-finite physics loss at epoch {epoch + 1}"
                )
            effective_pde_weight = args.pde_weight
            effective_boundary_weight = args.boundary_weight
            if variant == "progressive_physics":
                progress = min(
                    1.0,
                    (epoch - half_epochs + 1)
                    / max(1, args.epochs - half_epochs),
                )
                effective_pde_weight *= progress
                effective_boundary_weight *= progress
            if variant == "adaptive_pde":
                parameters = tuple(model.parameters())
                data_gradients = torch.autograd.grad(
                    data_loss,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                pde_gradients = torch.autograd.grad(
                    pde_loss,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                target_weight = (
                    0.5
                    * _gradient_norm(data_gradients)
                    / _gradient_norm(pde_gradients).clamp_min(1e-12)
                )
                target_weight = float(
                    torch.clamp(target_weight, min=1e-5, max=0.05)
                )
                adaptive_pde_weight = (
                    0.9 * adaptive_pde_weight + 0.1 * target_weight
                )
                effective_pde_weight = adaptive_pde_weight

            if variant in {"pcgrad_pde", "pcgrad_boundary"}:
                parameters = tuple(model.parameters())
                data_gradients = torch.autograd.grad(
                    data_loss,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                pde_gradients = torch.autograd.grad(
                    effective_pde_weight * pde_loss,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                boundary_gradients = torch.autograd.grad(
                    effective_boundary_weight * bc_loss,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                if variant == "pcgrad_pde":
                    pde_gradients = _project_conflicting_gradient(
                        pde_gradients, data_gradients
                    )
                else:
                    boundary_gradients = _project_conflicting_gradient(
                        boundary_gradients, data_gradients
                    )
                _assign_combined_gradients(
                    model,
                    (data_gradients, pde_gradients, boundary_gradients),
                )
                optimizer.step()
            else:
                total_loss = (
                    data_loss
                    + effective_pde_weight * pde_loss
                    + effective_boundary_weight * bc_loss
                )
                total_loss.backward()
                optimizer.step()
        else:
            total_loss = data_loss
            total_loss.backward()
            optimizer.step()
        if physics_active:
            weighted_pde_history.append(effective_pde_weight)

        if (
            (epoch + 1) % args.validation_interval == 0
            or epoch == args.epochs - 1
        ):
            model.eval()
            val_prediction, val_inference_seconds = _time_prediction(
                model, val_x, repeats=1
            )
            if not np.all(np.isfinite(val_prediction)):
                raise FloatingPointError(
                    f"Non-finite validation prediction at epoch {epoch + 1}"
                )
            val_records = _validation_records(
                val_x, val_y, val_prediction, val_metadata
            )
            val_summary = _aggregate_records(val_records)
            validation_score = val_summary["macro_mean_profile_relative_l2"]
            val_residuals = _residual_metrics(
                val_x, val_prediction, val_metadata
            )
            if validation_score < best_validation:
                best_validation = validation_score
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
            history.append(
                {
                    "epoch": epoch + 1,
                    "phase": (
                        "supervised"
                        if mode == "supervised" or epoch < half_epochs
                        else "physics_refinement"
                    ),
                    "train_batch_data_mse": float(data_loss.detach()),
                    "train_batch_pde_mse": float(pde_loss.detach()),
                    "train_batch_boundary_mse": float(bc_loss.detach()),
                    "effective_pde_weight": effective_pde_weight,
                    "effective_boundary_weight": (
                        effective_boundary_weight
                    ),
                    "validation_macro_mean_profile_relative_l2": (
                        validation_score
                    ),
                    "validation_voltage_complex_relative_l2": (
                        val_summary["voltage_macro_mean"][
                            "complex_relative_l2"
                        ]
                    ),
                    "validation_current_complex_relative_l2": (
                        val_summary["current_macro_mean"][
                            "complex_relative_l2"
                        ]
                    ),
                    "validation_pde_residual_mse": (
                        val_residuals["pde_residual_mse"]
                    ),
                    "validation_boundary_residual_mse": (
                        val_residuals["boundary_residual_mse"]
                    ),
                    "validation_inference_seconds": val_inference_seconds,
                }
            )

    training_seconds = time.perf_counter() - training_start
    model.load_state_dict(best_state)
    predictions, inference_seconds = _time_prediction(model, val_x)
    result = _evaluate_predictions(
        f"{mode}:{variant}",
        val_x,
        val_y,
        predictions,
        val_metadata,
        inference_seconds,
    )
    result.update(
        {
            "seed": seed,
            "best_epoch": best_epoch,
            "training_seconds": training_seconds,
            "epochs": args.epochs,
            "training_batch_size": args.batch_size,
            "pde_weight": (
                args.pde_weight
                if mode in {"pinn", "ablation"}
                else 0.0
            ),
            "boundary_weight": (
                args.boundary_weight
                if mode in {"pinn", "ablation"}
                else 0.0
            ),
            "variant": variant,
            "mean_effective_pde_weight": (
                float(np.mean(weighted_pde_history))
                if weighted_pde_history
                else 0.0
            ),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(model.state_dict(), output_dir / "best_validation_model.pt")
    _write_records(output_dir / "per_profile_validation.csv", result["per_profile"])
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = int(rss_raw if platform.system() == "Darwin" else rss_raw * 1024)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    config = {
        "method": mode,
        "variant": variant,
        "seed": seed,
        "epochs": args.epochs,
        "learning_rate_transition_epoch": half_epochs,
        "architecture": {
            "width": WIDTH,
            "hidden_layers": HIDDEN_LAYERS,
            "output_channels": [
                "scattered_voltage_real",
                "scattered_voltage_imag",
                "current_real",
                "current_imag",
            ],
            "parameter_count": parameter_count,
        },
        "optimization": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "physics_learning_rate": args.physics_learning_rate,
            "batch_size": args.batch_size,
            "validation_interval": args.validation_interval,
            "pde_weight": (
                args.pde_weight
                if mode in {"pinn", "ablation"}
                else 0.0
            ),
            "boundary_weight": (
                args.boundary_weight
                if mode in {"pinn", "ablation"}
                else 0.0
            ),
            "channel_target_scales": (
                channel_scales.tolist()
                if variant == "channel_standardized_loss"
                else None
            ),
            "variant_definition": {
                "fourier_frequency": "append sin/cos frequency bands 1,2,4,8",
                "fourier_spatial": "append sin/cos spatial bands 1,2,4,8",
                "multiscale": (
                    "append sin/cos frequency and spatial bands 1,2,4,8"
                ),
                "siren": "replace tanh MLP with omega0=30 sine layers",
                "zscore": (
                    "standardize fixed-scaled input features using training "
                    "rows only"
                ),
                "channel_standardized_loss": (
                    "divide each real output-channel residual by its "
                    "training-target standard deviation"
                ),
                "pcgrad_pde": (
                    "project weighted PDE gradient only when it conflicts "
                    "with the data gradient"
                ),
                "pcgrad_boundary": (
                    "project weighted boundary gradient only when it "
                    "conflicts with the data gradient"
                ),
                "progressive_physics": (
                    "linearly ramp PDE and boundary weights over the second "
                    "half of training"
                ),
                "adaptive_pde": (
                    "EMA-smoothed PDE weight targeting half the data-gradient "
                    "norm, clipped to [1e-5, 0.05]"
                ),
                "adaptive_collocation": (
                    "select highest-residual positions from a uniform "
                    "four-times candidate pool"
                ),
                "baseline": "no modification to the existing model behavior",
            }.get(variant, variant),
        },
        "split": {
            "training_frequency_indices": list(training_indices),
            "validation_frequency_indices": list(validation_indices),
            "training_frequency_hz": frequencies[list(training_indices)].tolist(),
            "validation_frequency_hz": frequencies[
                list(validation_indices)
            ].tolist(),
            "training_angles_deg": [list(x) for x in ANGLE_CASES_DEG],
            "validation_groups": "frequency_angle_profiles",
            "test_set_accessed": False,
            "heldout_angle_accessed": False,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "torch": torch.__version__,
        },
        "git": git_metadata,
        "runtime": {
            "training_seconds": training_seconds,
            "inference_seconds_per_validation_pass": inference_seconds,
            "peak_process_rss_bytes": peak_rss_bytes,
            "parameter_storage_bytes_fp32": parameter_count * 4,
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def _run_existing_checkpoints_and_interpolations(
    output_dir: Path,
    train_profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    validation_profiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    frequencies: np.ndarray,
    training_indices: tuple[int, ...],
    validation_indices: tuple[int, ...],
    git_metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    interpolation_dir = output_dir / "interpolations"
    _run_interpolation_baselines(
        interpolation_dir,
        {**train_profiles, **validation_profiles},
        frequencies,
        training_indices,
        validation_indices,
    )
    saved_dir = output_dir / "saved_checkpoints"
    _evaluate_saved_checkpoints(
        saved_dir,
        train_profiles,
        validation_profiles,
        training_indices,
        validation_indices,
    )
    config = {
        "split": {
            "training_frequency_indices": list(training_indices),
            "validation_frequency_indices": list(validation_indices),
            "training_frequency_hz": frequencies[list(training_indices)].tolist(),
            "validation_frequency_hz": frequencies[
                list(validation_indices)
            ].tolist(),
            "training_angles_deg": [list(x) for x in ANGLE_CASES_DEG],
            "test_set_accessed": False,
            "heldout_angle_accessed": False,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "torch": torch.__version__,
        },
        "git": git_metadata,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("validation-baselines", "pinn", "supervised", "ablation"),
        required=True,
    )
    parser.add_argument(
        "--variant",
        choices=ABLATION_VARIANTS,
        default="fourier_frequency",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_controlled_baselines"),
    )
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--validation-interval", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--physics-learning-rate", type=float, default=1e-4)
    parser.add_argument("--pde-weight", type=float, default=0.001)
    parser.add_argument("--boundary-weight", type=float, default=0.1)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("--epochs must be at least 2")
    if args.batch_size < 1 or args.validation_interval < 1:
        parser.error("batch size and validation interval must be positive")

    root = Path(__file__).resolve().parents[1]
    frequencies = np.linspace(300e6, 1.5e9, FREQUENCY_POINTS)
    positions = np.linspace(0.0, 1.0, PROFILE_POINTS)
    line = WireOverGround(
        length_m=1.0,
        height_m=0.01,
        radius_m=0.001,
        left_load_ohm=50.0,
        right_load_ohm=50.0,
        loss_model="lossless",
    )
    training_indices = tuple(
        index
        for index in range(len(frequencies))
        if index not in VALIDATION_FREQUENCY_INDICES
        and index not in TEST_FREQUENCY_INDICES
    )
    validation_indices = VALIDATION_FREQUENCY_INDICES
    profiles_to_generate = tuple(sorted(set(training_indices + validation_indices)))
    profiles = _build_profiles(
        line, frequencies, positions, profiles_to_generate
    )
    train_profiles = {
        key: value
        for key, value in profiles.items()
        if key[1] in training_indices
    }
    validation_profiles = {
        key: value
        for key, value in profiles.items()
        if key[1] in validation_indices
    }
    git_metadata = _git_metadata(root)

    if args.mode == "validation-baselines":
        _run_existing_checkpoints_and_interpolations(
            args.output_dir,
            train_profiles,
            validation_profiles,
            frequencies,
            training_indices,
            validation_indices,
            git_metadata,
        )
        return

    if args.mode == "ablation":
        method_dir = (
            args.output_dir / "ablations" / args.variant / f"seed_{args.seed}"
        )
    else:
        method_dir = args.output_dir / args.mode / f"seed_{args.seed}"
    _train_neural_baseline(
        method_dir,
        args.mode,
        args.seed,
        args,
        frequencies,
        train_profiles,
        validation_profiles,
        training_indices,
        validation_indices,
        git_metadata,
        variant=args.variant if args.mode == "ablation" else "baseline",
    )


if __name__ == "__main__":
    main()
