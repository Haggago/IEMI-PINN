#!/usr/bin/env python3
"""Fit and test the source-conditioned PINN against OpenEMS wire profiles."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from iemi_pinn.field_to_line import (
    C0,
    WireOverGround,
    plane_wave_electric_field,
)
from iemi_pinn.radiated_pinn import (
    FREQUENCY_SCALE_HZ,
    LENGTH_SCALE_M,
    REFERENCE_IMPEDANCE_OHM,
    RadiatedWirePINN,
    boundary_loss,
    build_case_features,
    pde_loss,
)


def _read_openems_profiles(
    csv_path: Path, metadata_path: Path, loss_model: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("solver") != "openEMS":
        raise ValueError("profile metadata must identify openEMS as the solver")

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"no profile rows in {csv_path}")

    def constant(column: str, cast=float):
        values = {cast(row[column]) for row in rows}
        if len(values) != 1:
            raise ValueError(f"profile data must contain one {column} value")
        return values.pop()

    theta_deg = constant("theta_inc_deg")
    phi_deg = constant("phi_inc_deg")
    polarizations = {row["polarization"] for row in rows}
    if polarizations != {"p"}:
        raise ValueError("this PINN input path currently requires p polarization")
    length_m = constant("length_m")
    height_m = constant("height_m")
    radius_m = constant("wire_radius_m")
    zl_ohm = constant("zl_ohm")
    zr_ohm = constant("zr_ohm")
    scalar_parameters = (
        theta_deg,
        phi_deg,
        length_m,
        height_m,
        radius_m,
        zl_ohm,
        zr_ohm,
    )
    if not np.all(np.isfinite(scalar_parameters)):
        raise ValueError("profile geometry and angles must be finite")
    metadata_parameters = metadata.get("parameters", {})
    if metadata_parameters:
        expected = {
            "theta_inc_deg": [theta_deg],
            "phi_inc_deg": phi_deg,
            "length_m": length_m,
            "height_m": height_m,
            "wire_radius_m": radius_m,
            "zl_ohm": zl_ohm,
            "zr_ohm": zr_ohm,
        }
        for key, value in expected.items():
            recorded = metadata_parameters.get(key)
            if key == "theta_inc_deg":
                if recorded is None or list(recorded) != value:
                    raise ValueError(f"profile metadata mismatch for {key}")
            elif recorded is None or not np.isclose(recorded, value):
                raise ValueError(f"profile metadata mismatch for {key}")
        if metadata_parameters.get("wire_shape") != "cylinder":
            raise ValueError("the Agrawal PINN requires a cylindrical wire case")
    theta_rad, phi_rad, eta_rad = np.deg2rad(
        [theta_deg, phi_deg, 90.0]
    )
    line = WireOverGround(
        length_m=length_m,
        height_m=height_m,
        radius_m=radius_m,
        left_load_ohm=zl_ohm,
        right_load_ohm=zr_ohm,
        origin_x_m=-0.5 * length_m,
        loss_model=loss_model,
    )

    grouped: dict[float, dict[float, dict[str, str]]] = {}
    for row in rows:
        frequency = float(row["frequency_hz"])
        position = float(row["position_m"])
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ValueError("profile frequencies must be finite and positive")
        if not -0.5 * length_m < position < 0.5 * length_m:
            raise ValueError("profile probes must lie inside the wire endpoints")
        profile = grouped.setdefault(frequency, {})
        if position in profile:
            raise ValueError(
                f"duplicate profile row at {frequency:g} Hz, {position:g} m"
            )
        profile[position] = row

    frequencies = np.array(sorted(grouped), dtype=np.float64)
    positions = np.array(sorted(next(iter(grouped.values()))), dtype=np.float64)
    if frequencies.size < 5:
        raise ValueError("at least five distinct frequencies are required")
    if positions.size < 3 or not np.all(np.diff(positions) > 0.0):
        raise ValueError("at least three distinct profile positions are required")
    if any(set(group) != set(positions) for group in grouped.values()):
        raise ValueError("every frequency must use the same profile positions")

    position_norm = (positions + 0.5 * length_m) / length_m
    feature_rows = []
    target_rows = []
    p_direction = np.array(
        [
            np.cos(theta_rad) * np.cos(phi_rad),
            np.cos(theta_rad) * np.sin(phi_rad),
            np.sin(theta_rad),
        ]
    )
    for frequency in frequencies:
        ordered_rows = [grouped[frequency][position] for position in positions]
        features = build_case_features(
            position_norm,
            frequency,
            theta_rad,
            phi_rad,
            eta_rad,
            line,
        )
        local_field = plane_wave_electric_field(
            frequency,
            [[0.0, 0.0, height_m]],
            theta_rad,
            phi_rad,
            eta_rad,
        )[0]
        field_factor = complex(np.dot(local_field, p_direction))
        incident = np.array(
            [
                float(row["incident_e_re_v_s_per_m"])
                + 1j * float(row["incident_e_im_v_s_per_m"])
                for row in ordered_rows
            ],
            dtype=np.complex128,
        )
        if np.any(~np.isfinite(incident)) or np.any(
            np.abs(incident) <= np.max(np.abs(incident)) * 1e-10
        ):
            raise ValueError(
                f"invalid or near-zero incident-field reference at {frequency:g} Hz"
            )
        measured_voltage = np.array(
            [
                float(row["voltage_re_v_s"])
                + 1j * float(row["voltage_im_v_s"])
                for row in ordered_rows
            ]
        )
        measured_current = np.array(
            [
                float(row["current_re_a_s"])
                + 1j * float(row["current_im_a_s"])
                for row in ordered_rows
            ]
        )
        total_voltage = measured_voltage / incident * field_factor / length_m
        normalized_current = (
            measured_current
            / incident
            * field_factor
            * REFERENCE_IMPEDANCE_OHM
            / length_m
        )
        source_phase = (
            features[:, 2]
            * 2.0
            * np.pi
            * frequency
            * length_m
            / C0
            * position_norm
        )
        external_voltage = (
            features[:, 5] + 1j * features[:, 6]
        ) * np.exp(-1j * source_phase)
        scattered_voltage = total_voltage - external_voltage
        target = np.column_stack(
            (
                scattered_voltage.real,
                scattered_voltage.imag,
                normalized_current.real,
                normalized_current.imag,
            )
        )
        feature_rows.append(features)
        target_rows.append(target.astype(np.float32))

    return (
        frequencies,
        positions,
        np.stack(feature_rows),
        np.stack(target_rows),
        metadata,
    )


def _default_metadata_path(profiles_csv: Path) -> Path:
    direct_path = profiles_csv.with_suffix(".metadata.json")
    if direct_path.exists():
        return direct_path
    response_name = profiles_csv.name.replace(
        "radiated-profile-", "radiated-response-", 1
    )
    response_path = profiles_csv.with_name(response_name).with_suffix(
        ".metadata.json"
    )
    if response_path.exists():
        return response_path
    raise FileNotFoundError(
        "could not find profile or paired response metadata; pass --metadata"
    )


def _physical_profile(features: np.ndarray, values: np.ndarray):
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
    voltage = values[:, 0] + 1j * values[:, 1]
    current = values[:, 2] + 1j * values[:, 3]
    external = (features[:, 5] + 1j * features[:, 6]) * np.exp(-1j * phase)
    return voltage + external, current


def _relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    denominator = np.linalg.norm(reference)
    if not np.isfinite(denominator) or denominator == 0.0:
        raise ValueError("reference profile must have a finite nonzero norm")
    return float(np.linalg.norm(prediction - reference) / denominator)


def _metrics(features: np.ndarray, reference: np.ndarray, prediction: np.ndarray):
    reference_v, reference_i = _physical_profile(features, reference)
    prediction_v, prediction_i = _physical_profile(features, prediction)
    return {
        "voltage_complex_relative_l2": _relative_l2(
            prediction_v, reference_v
        ),
        "current_complex_relative_l2": _relative_l2(
            prediction_i, reference_i
        ),
        "mean_profile_relative_l2": 0.5
        * (
            _relative_l2(prediction_v, reference_v)
            + _relative_l2(prediction_i, reference_i)
        ),
    }


def _frequency_splits(frequency_count: int):
    interior = np.arange(1, frequency_count - 1)
    validation = interior[::4]
    test = interior[2::4]
    if not validation.size or not test.size:
        raise ValueError("frequency grid is too small for grouped holdouts")
    training = np.array(
        sorted(set(range(frequency_count)) - set(validation) - set(test)),
        dtype=int,
    )
    return training, validation, test


def _interpolate_frequency_targets(
    frequencies: np.ndarray,
    targets: np.ndarray,
    training_indices: np.ndarray,
    test_indices: np.ndarray,
) -> np.ndarray:
    train_frequency = frequencies[training_indices]
    train_targets = targets[training_indices]
    result = np.empty_like(targets[test_indices])
    for output_index, frequency_index in enumerate(test_indices):
        for position_index in range(targets.shape[1]):
            for component_index in range(targets.shape[2]):
                result[output_index, position_index, component_index] = np.interp(
                    frequencies[frequency_index],
                    train_frequency,
                    train_targets[:, position_index, component_index],
                )
    return result


def _predict(model, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(features)).cpu().numpy()


def _reference_status(args: argparse.Namespace, metadata: dict) -> tuple[str, dict]:
    evidence_paths = (args.time_evidence, args.mesh_evidence)
    if any(evidence_paths) and not all(evidence_paths):
        raise ValueError("both time and mesh convergence evidence are required")
    if all(evidence_paths):
        evidence = {
            "time": json.loads(
                args.time_evidence.read_text(encoding="utf-8")
            ),
            "mesh": json.loads(
                args.mesh_evidence.read_text(encoding="utf-8")
            ),
        }
        for label, item in evidence.items():
            if item.get("passes") is not True:
                raise ValueError(f"{label} convergence evidence did not pass")
            fine_profile = item.get("fine_profile")
            if fine_profile is None or (
                Path(fine_profile).resolve() != args.profiles_csv.resolve()
            ):
                raise ValueError(
                    f"{label} evidence must identify the training profile CSV "
                    "as its fine_profile"
                )
        return "mesh_time_gates_passed", {
            label: str(path)
            for label, path in zip(("time", "mesh"), evidence_paths)
        }
    if args.allow_unconverged_reference:
        return (
            metadata.get("diagnostic_status", "not_convergence_certified"),
            {},
        )
    raise ValueError(
        "training requires passing --time-evidence and --mesh-evidence JSON "
        "files that identify this profile CSV as fine_profile; use "
        "--allow-unconverged-reference only for diagnostic training"
    )


def train(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    frequencies, positions, features, targets, metadata = _read_openems_profiles(
        args.profiles_csv,
        args.metadata or _default_metadata_path(args.profiles_csv),
        args.loss_model,
    )
    reference_status, convergence_evidence = _reference_status(args, metadata)

    training_indices, validation_indices, test_indices = _frequency_splits(
        len(frequencies)
    )
    train_x = features[training_indices].reshape(-1, features.shape[-1])
    train_y = targets[training_indices].reshape(-1, targets.shape[-1])
    validation_x = features[validation_indices].reshape(
        -1, features.shape[-1]
    )
    validation_y = targets[validation_indices].reshape(-1, targets.shape[-1])
    test_x = features[test_indices].reshape(-1, features.shape[-1])
    test_y = targets[test_indices].reshape(-1, targets.shape[-1])
    boundary_x = features[training_indices, 0, :]
    validation_boundary_x = features[validation_indices, 0, :]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = RadiatedWirePINN(width=args.width, hidden_layers=args.layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_x_tensor = torch.from_numpy(train_x)
    train_y_tensor = torch.from_numpy(train_y)
    boundary_tensor = torch.from_numpy(boundary_x)
    pretrain_epochs = args.epochs // 2
    best_states = {"data_only": None, "physics_finetuned": None}
    best_scores = {
        "data_only": float("inf"),
        "physics_finetuned": float("inf"),
    }
    best_overall = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history = []

    for epoch in range(args.epochs):
        if epoch == pretrain_epochs:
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
        data_term = torch.mean((prediction - batch_y) ** 2)
        pde_term = torch.zeros((), dtype=torch.float32)
        boundary_term = torch.zeros((), dtype=torch.float32)
        if epoch >= pretrain_epochs:
            collocation = batch_x.detach().clone()
            collocation[:, 0] = torch.rand(len(collocation))
            pde_term = pde_loss(model, collocation)
            boundary_term = boundary_loss(model, boundary_tensor)
            total_loss = (
                data_term
                + args.pde_weight * pde_term
                + args.boundary_weight * boundary_term
            )
        else:
            total_loss = data_term
        total_loss.backward()
        optimizer.step()

        if epoch % args.validation_interval == 0 or epoch == args.epochs - 1:
            validation_prediction = _predict(model, validation_x)
            validation_metrics = _metrics(
                validation_x, validation_y, validation_prediction
            )
            score = validation_metrics["mean_profile_relative_l2"]
            phase = (
                "data_only" if epoch < pretrain_epochs else "physics_finetuned"
            )
            if score < best_scores[phase]:
                best_scores[phase] = score
                best_states[phase] = copy.deepcopy(model.state_dict())
            if score < best_overall:
                best_overall = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
            history.append(
                {
                    "epoch": epoch + 1,
                    "phase": phase,
                    "training_data_loss": float(data_term.detach()),
                    "pde_loss": float(pde_term.detach()),
                    "boundary_loss": float(boundary_term.detach()),
                    "validation_mean_profile_relative_l2": score,
                }
            )

    model.load_state_dict(best_state)
    test_prediction = _predict(model, test_x)
    interpolation = _interpolate_frequency_targets(
        frequencies, targets, training_indices, test_indices
    ).reshape(-1, targets.shape[-1])
    result = {
        "description": (
            "OpenEMS-profile-supervised source-conditioned Agrawal PINN; "
            "frequency groups, not individual profile rows, are held out."
        ),
        "reference_status": reference_status,
        "convergence_evidence": convergence_evidence,
        "source_csv": str(args.profiles_csv),
        "openems_version": metadata.get("openems_version"),
        "geometry": metadata.get("parameters"),
        "normalization": (
            "OpenEMS profile spectra are divided by the recorded reference "
            "field spectrum and converted to the analytic p-projected field "
            "at (0,0,height) per incident E0 at the ground-plane origin. "
            "Voltage and current are scaled by E0*L and E0*L/Zref."
        ),
        "frequency_split_hz": {
            "training": frequencies[training_indices].tolist(),
            "validation": frequencies[validation_indices].tolist(),
            "test": frequencies[test_indices].tolist(),
        },
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "width": args.width,
            "hidden_layers": args.layers,
            "pde_weight": args.pde_weight,
            "boundary_weight": args.boundary_weight,
            "training_seconds": time.perf_counter() - started,
        },
        "validation": _metrics(
            validation_x, validation_y, _predict(model, validation_x)
        ),
        "heldout_test": {
            "pinn": _metrics(test_x, test_y, test_prediction),
            "linear_frequency_interpolation": _metrics(
                test_x, test_y, interpolation
            ),
        },
        "physics_residuals": {
            "pde_loss": float(
                pde_loss(model, torch.from_numpy(validation_x)).detach()
            ),
            "boundary_loss": float(
                boundary_loss(
                    model, torch.from_numpy(validation_boundary_x)
                ).detach()
            ),
        },
        "limitations": [
            "The PINN uses the reduced Agrawal line equations, not 3-D Maxwell equations.",
            "One incidence angle and one cable geometry do not test physical-configuration generalization.",
            "Frequency-domain profiles do not establish transient-waveform accuracy.",
            "Results are diagnostic only unless matching passing time and mesh comparison evidence is supplied.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "openems_radiated_pinn_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(model.state_dict(), args.output_dir / "openems_radiated_pinn.pt")
    np.savetxt(
        args.output_dir / "heldout_predictions.csv",
        np.column_stack((test_x[:, 0], test_x[:, 1] * FREQUENCY_SCALE_HZ,
                         test_y, test_prediction, interpolation)),
        delimiter=",",
        header=(
            "position_norm,frequency_hz,target_vs_re,target_vs_im,"
            "target_i_re,target_i_im,pinn_vs_re,pinn_vs_im,pinn_i_re,"
            "pinn_i_im,linear_vs_re,linear_vs_im,linear_i_re,linear_i_im"
        ),
        comments="",
    )

    selected_frequency = frequencies[test_indices[0]]
    frequency_offset = int(np.flatnonzero(frequencies == selected_frequency)[0])
    length_m = float(metadata["parameters"]["length_m"])
    position_norm = (positions + 0.5 * length_m) / length_m
    reference_v, reference_i = _physical_profile(
        features[frequency_offset], targets[frequency_offset]
    )
    predicted_v, predicted_i = _physical_profile(
        features[frequency_offset],
        _predict(model, features[frequency_offset]),
    )
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(position_norm, np.abs(reference_v), "o-", label="OpenEMS")
    axes[0].plot(position_norm, np.abs(predicted_v), "--", label="PINN")
    axes[0].set_ylabel(r"$|V/(E_0L)|$")
    axes[1].plot(position_norm, np.abs(reference_i), "o-", label="OpenEMS")
    axes[1].plot(position_norm, np.abs(predicted_i), "--", label="PINN")
    axes[1].set_ylabel(r"$|I Z_0/(E_0L)|$")
    axes[1].set_xlabel("Normalized line position")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle(
        f"OpenEMS-conditioned PINN, held-out {selected_frequency / 1e9:g} GHz"
    )
    figure.tight_layout()
    figure.savefig(args.output_dir / "heldout_profile.png", dpi=180)
    plt.close(figure)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles-csv", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--loss-model", choices=("lossless", "copper"),
                        default="lossless")
    parser.add_argument("--allow-unconverged-reference", action="store_true")
    parser.add_argument("--time-evidence", type=Path)
    parser.add_argument("--mesh-evidence", type=Path)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-interval", type=int, default=25)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--physics-learning-rate", type=float, default=1e-4)
    parser.add_argument("--pde-weight", type=float, default=1e-3)
    parser.add_argument("--boundary-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("--epochs must be at least 2")
    if args.batch_size < 1 or args.validation_interval < 1:
        parser.error("--batch-size and --validation-interval must be positive")
    train(args)


if __name__ == "__main__":
    main()
