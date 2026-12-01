#!/usr/bin/env python3
"""Train and evaluate a source-conditioned PINN for an unshielded wire."""

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from iemi_pinn.field_to_line import WireOverGround
from iemi_pinn.radiated_pinn import (
    FREQUENCY_SCALE_HZ,
    LENGTH_SCALE_M,
    REFERENCE_IMPEDANCE_OHM,
    RadiatedWirePINN,
    boundary_loss,
    build_case_features,
    build_profile_targets,
    pde_loss,
)


ANGLE_CASES_DEG = (
    (15.0, 0.0, 45.0),
    (30.0, 90.0, 90.0),
    (60.0, 0.0, 90.0),
    (75.0, 90.0, 45.0),
    (30.0, 0.0, 135.0),
    (60.0, 90.0, 45.0),
)
HELDOUT_ANGLE_DEG = (45.0, 0.0, 90.0)
VALIDATION_FREQUENCY_INDICES = (3, 8, 13, 18)
TEST_FREQUENCY_INDICES = (1, 6, 11, 16)


def _complex_profile(features, values):
    """Convert normalized scattered PINN outputs to total V/E0 and I/E0."""
    position = features[:, 0]
    frequency = features[:, 1] * FREQUENCY_SCALE_HZ
    length = features[:, 15] * LENGTH_SCALE_M
    phase = (
        features[:, 2]
        * 2.0
        * np.pi
        * frequency
        * length
        / 299_792_458.0
        * position
    )
    scattered_voltage = values[:, 0] + 1j * values[:, 1]
    current = values[:, 2] + 1j * values[:, 3]
    external_voltage = features[:, 5] + 1j * features[:, 6]
    total_voltage = scattered_voltage + external_voltage * np.exp(-1j * phase)
    return total_voltage, current


def _relative_l2(prediction, reference):
    denominator = np.linalg.norm(reference)
    if denominator == 0.0:
        return 0.0 if np.linalg.norm(prediction) == 0.0 else float("inf")
    return float(np.linalg.norm(prediction - reference) / denominator)


def _build_dataset(frequencies, positions, line):
    dataset = {}
    angle_cases = ANGLE_CASES_DEG + (HELDOUT_ANGLE_DEG,)
    for angle_index, angles_deg in enumerate(angle_cases):
        angles_rad = tuple(np.deg2rad(angles_deg))
        for frequency_index, frequency_hz in enumerate(frequencies):
            features = build_case_features(
                positions,
                frequency_hz,
                *angles_rad,
                model=line,
            )
            targets = build_profile_targets(
                frequency_hz,
                *angles_rad,
                position_norm=positions,
                model=line,
            )
            dataset[(angle_index, frequency_index)] = (features, targets)
    return dataset


def _stack_cases(dataset, angle_indices, frequency_indices):
    features = []
    targets = []
    for angle_index in angle_indices:
        for frequency_index in frequency_indices:
            case_features, case_targets = dataset[
                (angle_index, frequency_index)
            ]
            features.append(case_features)
            targets.append(case_targets)
    return np.concatenate(features), np.concatenate(targets)


def _predict(model, features, batch_size=4096):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.as_tensor(features[start : start + batch_size])
            predictions.append(model(batch).cpu().numpy())
    return np.concatenate(predictions)


def _profile_metrics(features, targets, predictions):
    reference_v, reference_i = _complex_profile(features, targets)
    predicted_v, predicted_i = _complex_profile(features, predictions)
    return {
        "voltage_complex_relative_l2": _relative_l2(predicted_v, reference_v),
        "current_complex_relative_l2": _relative_l2(predicted_i, reference_i),
        "mean_profile_relative_l2": 0.5
        * (
            _relative_l2(predicted_v, reference_v)
            + _relative_l2(predicted_i, reference_i)
        ),
    }


def _frequency_interpolation(dataset, angle_indices, frequency_indices,
                             training_indices, frequencies):
    predictions = []
    references = []
    features_out = []
    train_frequencies = frequencies[list(training_indices)]
    for angle_index in angle_indices:
        training_values = [
            dataset[(angle_index, index)][1]
            for index in training_indices
        ]
        train_targets = np.stack(training_values)
        for frequency_index in frequency_indices:
            case_features, case_targets = dataset[
                (angle_index, frequency_index)
            ]
            frequency_hz = frequencies[frequency_index]
            right_index = int(np.searchsorted(train_frequencies, frequency_hz))
            right_index = min(max(right_index, 1), len(train_frequencies) - 1)
            left_index = right_index - 1
            fraction = (
                (frequency_hz - train_frequencies[left_index])
                / (train_frequencies[right_index] - train_frequencies[left_index])
            )
            prediction = (
                (1.0 - fraction) * train_targets[left_index]
                + fraction * train_targets[right_index]
            )
            predictions.append(prediction)
            references.append(case_targets)
            features_out.append(case_features)
    return (
        np.concatenate(features_out),
        np.concatenate(references),
        np.concatenate(predictions),
    )


def _train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    positions = np.linspace(0.0, 1.0, args.profile_points)
    frequencies = np.linspace(300e6, 1.5e9, args.frequency_points)
    line = WireOverGround(
        length_m=args.length_m,
        height_m=args.height_m,
        radius_m=args.wire_radius_m,
        left_load_ohm=args.load_ohm,
        right_load_ohm=args.load_ohm,
        loss_model="copper" if args.copper_loss else "lossless",
    )
    dataset = _build_dataset(frequencies, positions, line)

    training_indices = tuple(
        index
        for index in range(len(frequencies))
        if index not in VALIDATION_FREQUENCY_INDICES
        and index not in TEST_FREQUENCY_INDICES
    )
    training_angles = tuple(range(len(ANGLE_CASES_DEG)))
    validation_angles = training_angles
    test_angles = training_angles
    train_x, train_y = _stack_cases(
        dataset, training_angles, training_indices
    )
    validation_x, validation_y = _stack_cases(
        dataset, validation_angles, VALIDATION_FREQUENCY_INDICES
    )
    test_x, test_y = _stack_cases(
        dataset, test_angles, TEST_FREQUENCY_INDICES
    )
    heldout_angle_x, heldout_angle_y = _stack_cases(
        dataset, (len(ANGLE_CASES_DEG),), range(len(frequencies))
    )

    boundary_cases = []
    for angle_index in training_angles:
        for frequency_index in training_indices:
            case_features, _ = dataset[(angle_index, frequency_index)]
            boundary_cases.append(case_features[[0]])
    boundary_x = np.concatenate(boundary_cases)

    model = RadiatedWirePINN(width=args.width, hidden_layers=args.layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_x_tensor = torch.from_numpy(train_x)
    train_y_tensor = torch.from_numpy(train_y)
    boundary_tensor = torch.from_numpy(boundary_x)
    rng = np.random.default_rng(args.seed)
    best_validation = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    phase_best_validation = {
        "pretraining": float("inf"),
        "physics_finetuned": float("inf"),
    }
    phase_best_state = {
        "pretraining": None,
        "physics_finetuned": None,
    }
    history = []
    pretrain_epochs = args.epochs // 2

    for epoch in range(args.epochs):
        if epoch == pretrain_epochs:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = args.physics_learning_rate
        model.train()
        batch_indices = rng.integers(
            0, len(train_x_tensor), size=min(args.batch_size, len(train_x_tensor))
        )
        data_x = train_x_tensor[batch_indices]
        data_y = train_y_tensor[batch_indices]
        optimizer.zero_grad()
        prediction = model(data_x)
        data_term = torch.mean((prediction - data_y) ** 2)

        pde_term = torch.zeros((), dtype=torch.float32)
        boundary_term = torch.zeros((), dtype=torch.float32)
        if epoch >= pretrain_epochs:
            collocation = data_x.detach().clone()
            collocation[:, 0] = torch.rand(len(collocation))
            pde_term = pde_loss(model, collocation)
            boundary_term = boundary_loss(model, boundary_tensor)
            total_loss = (
                data_term + args.pde_weight * pde_term
                + args.boundary_weight * boundary_term
            )
        else:
            total_loss = data_term
        total_loss.backward()
        optimizer.step()

        if epoch % args.validation_interval == 0 or epoch == args.epochs - 1:
            validation_prediction = _predict(model, validation_x)
            validation_metrics = _profile_metrics(
                validation_x, validation_y, validation_prediction
            )
            score = validation_metrics["mean_profile_relative_l2"]
            if score < best_validation:
                best_validation = score
                best_state = copy.deepcopy(model.state_dict())
            phase = (
                "pretraining"
                if epoch < pretrain_epochs
                else "physics_finetuned"
            )
            if score < phase_best_validation[phase]:
                phase_best_validation[phase] = score
                phase_best_state[phase] = copy.deepcopy(model.state_dict())
            history.append(
                {
                    "epoch": epoch + 1,
                    "training_data_loss": float(data_term.detach()),
                    "pde_loss": float(pde_term.detach()),
                    "boundary_loss": float(boundary_term.detach()),
                    "validation_mean_profile_relative_l2": score,
                }
            )

    phase_metrics = {}
    for phase, state in phase_best_state.items():
        if state is None:
            continue
        model.load_state_dict(state)
        phase_metrics[phase] = {
            "validation": _profile_metrics(
                validation_x, validation_y, _predict(model, validation_x)
            ),
            "frequency_heldout": _profile_metrics(
                test_x, test_y, _predict(model, test_x)
            ),
            "angle_heldout": _profile_metrics(
                heldout_angle_x,
                heldout_angle_y,
                _predict(model, heldout_angle_x),
            ),
            "validation_physics": {
                "pde_loss": float(
                    pde_loss(
                        model, torch.from_numpy(validation_x)
                    ).detach()
                ),
                "boundary_loss": float(
                    boundary_loss(
                        model,
                        torch.from_numpy(
                            validation_x[:: args.profile_points]
                        ),
                    ).detach()
                ),
            },
        }
    model.load_state_dict(best_state)

    test_prediction = _predict(model, test_x)
    heldout_angle_prediction = _predict(model, heldout_angle_x)
    interpolation_x, interpolation_y, interpolation_prediction = (
        _frequency_interpolation(
            dataset,
            test_angles,
            TEST_FREQUENCY_INDICES,
            training_indices,
            frequencies,
        )
    )
    metrics = {
        "description": (
            "Source-conditioned Agrawal TL PINN benchmark; reference profiles "
            "are generated by the independent SciPy solve_ivp implementation."
        ),
        "source_status": (
            "Analytical PEC-reflected plane-wave source; OpenEMS full-wave "
            "convergence is evaluated separately."
        ),
        "line_model": {
            "length_m": args.length_m,
            "height_m": args.height_m,
            "wire_radius_m": args.wire_radius_m,
            "load_ohm": args.load_ohm,
            "loss_model": line.loss_model,
            "frequency_points_hz": frequencies.tolist(),
            "profile_points": args.profile_points,
        },
        "split": {
            "training_angle_cases_deg": [list(x) for x in ANGLE_CASES_DEG],
            "heldout_angle_case_deg": list(HELDOUT_ANGLE_DEG),
            "training_frequency_indices": list(training_indices),
            "validation_frequency_indices": list(VALIDATION_FREQUENCY_INDICES),
            "test_frequency_indices": list(TEST_FREQUENCY_INDICES),
        },
        "training": {
            "epochs": args.epochs,
            "pretrain_epochs": pretrain_epochs,
            "width": args.width,
            "hidden_layers": args.layers,
            "pde_weight": args.pde_weight,
            "boundary_weight": args.boundary_weight,
            "physics_learning_rate": args.physics_learning_rate,
            "best_validation_mean_profile_relative_l2": best_validation,
            "best_epoch": min(
                history,
                key=lambda row: row["validation_mean_profile_relative_l2"],
            )["epoch"],
        },
        "phase_comparison": {
            "selected_phase": min(
                phase_metrics,
                key=lambda phase: phase_metrics[phase]["validation"][
                    "mean_profile_relative_l2"
                ],
            ),
            **phase_metrics,
        },
        "validation": _profile_metrics(
            validation_x, validation_y, _predict(model, validation_x)
        ),
        "validation_physics": {
            "pde_loss": float(
                pde_loss(model, torch.from_numpy(validation_x)).detach()
            ),
            "boundary_loss": float(
                boundary_loss(
                    model,
                    torch.from_numpy(
                        validation_x[:: args.profile_points]
                    ),
                ).detach()
            ),
        },
        "frequency_heldout": {
            "pinn": _profile_metrics(test_x, test_y, test_prediction),
            "linear_frequency_interpolation": _profile_metrics(
                interpolation_x, interpolation_y, interpolation_prediction
            ),
        },
        "angle_heldout": _profile_metrics(
            heldout_angle_x, heldout_angle_y, heldout_angle_prediction
        ),
        "independent_full_wave_validation": {
            "status": "not_yet_converged",
            "note": (
                "The reduced line model and PINN are not physically validated "
                "until mesh- and time-refined OpenEMS profiles pass the "
                "declared convergence and accuracy gates."
            ),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "radiated_source_pinn_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(model.state_dict(), args.output_dir / "radiated_source_pinn.pt")
    for phase, state in phase_best_state.items():
        if state is not None:
            torch.save(
                state,
                args.output_dir / f"radiated_source_pinn_{phase}.pt",
            )

    np.savetxt(
        args.output_dir / "frequency_test_predictions.csv",
        np.column_stack(
            (
                test_x[:, 0],
                test_x[:, 1] * FREQUENCY_SCALE_HZ,
                test_y,
                test_prediction,
            )
        ),
        delimiter=",",
        header=(
            "position_norm,frequency_hz,target_vs_re,target_vs_im,"
            "target_i_re,target_i_im,pred_vs_re,pred_vs_im,"
            "pred_i_re,pred_i_im"
        ),
        comments="",
    )

    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    selected_frequency = 0.9e9
    selected_angle_index = 0
    selected_frequency_index = int(
        np.argmin(np.abs(frequencies - selected_frequency))
    )
    selected_features, selected_targets = dataset[
        (selected_angle_index, selected_frequency_index)
    ]
    selected_prediction = _predict(model, selected_features)
    target_v, target_i = _complex_profile(selected_features, selected_targets)
    predicted_v, predicted_i = _complex_profile(
        selected_features, selected_prediction
    )
    axes[0].plot(positions, np.abs(target_v), label="solve_ivp reference")
    axes[0].plot(positions, np.abs(predicted_v), "--", label="PINN")
    axes[0].set_ylabel(r"$|V/E_0|/L$ (normalized)")
    axes[1].plot(positions, np.abs(target_i), label="solve_ivp reference")
    axes[1].plot(positions, np.abs(predicted_i), "--", label="PINN")
    axes[1].set_ylabel(r"$|I/E_0|Z_0/L$ (normalized)")
    axes[1].set_xlabel("Normalized position")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle("Radiated-source PINN versus field-to-line reference")
    figure.tight_layout()
    figure.savefig(args.output_dir / "radiated_source_pinn_profile.png", dpi=180)
    plt.close(figure)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/radiated_source_pinn"))
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--validation-interval", type=int, default=25)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--pde-weight", type=float, default=0.001)
    parser.add_argument("--boundary-weight", type=float, default=0.1)
    parser.add_argument("--physics-learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--frequency-points", type=int, default=21)
    parser.add_argument("--profile-points", type=int, default=33)
    parser.add_argument("--length-m", type=float, default=1.0)
    parser.add_argument("--height-m", type=float, default=0.01)
    parser.add_argument("--wire-radius-m", type=float, default=0.001)
    parser.add_argument("--load-ohm", type=float, default=50.0)
    parser.add_argument("--copper-loss", action="store_true")
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("--epochs must be at least 2")
    if args.batch_size < 1 or args.validation_interval < 1:
        parser.error("--batch-size and --validation-interval must be positive")
    if (
        not np.isfinite(args.learning_rate)
        or not np.isfinite(args.physics_learning_rate)
        or args.learning_rate <= 0.0
        or args.physics_learning_rate <= 0.0
    ):
        parser.error("learning rates must be positive")
    if (
        not np.isfinite(args.pde_weight)
        or not np.isfinite(args.boundary_weight)
        or args.pde_weight < 0.0
        or args.boundary_weight < 0.0
    ):
        parser.error("physics loss weights must be nonnegative")
    if args.frequency_points != 21:
        parser.error(
            "the fixed frequency-group split currently requires 21 points"
        )
    if args.profile_points < 2:
        parser.error("--profile-points must be at least 2")
    _train(args)


if __name__ == "__main__":
    main()
