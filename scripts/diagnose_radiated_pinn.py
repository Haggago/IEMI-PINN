#!/usr/bin/env python3
"""Reproduce low-cost diagnostics for saved radiated PINN checkpoints.

This script performs inference and gradient probes only. It does not optimize
models or write to existing checkpoints/results.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from iemi_pinn.field_to_line import WireOverGround
from iemi_pinn.radiated_pinn import (
    FEATURE_INPUT_SCALES,
    RadiatedWirePINN,
    boundary_loss,
    boundary_residuals,
    pde_loss,
    telegrapher_residuals,
)
from train_radiated_source_pinn import (
    ANGLE_CASES_DEG,
    HELDOUT_ANGLE_DEG,
    _build_dataset,
    _frequency_interpolation,
    _predict,
    _profile_metrics,
    _stack_cases,
)
from train_openems_radiated_pinn import (
    _default_metadata_path,
    _frequency_splits,
    _read_openems_profiles,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "outputs/radiated_source_pinn_phase_comparison"
OPENEMS_RUN = ROOT / "outputs/openems_radiated_pinn_lambda12_t40_diagnostic"

FEATURE_NAMES = (
    "position_norm",
    "frequency_scaled",
    "longitudinal_wave_number_ratio",
    "source_real",
    "source_imag",
    "external_voltage_real_scaled",
    "external_voltage_imag_scaled",
    "left_load_real_scaled",
    "left_load_imag_scaled",
    "right_load_real_scaled",
    "right_load_imag_scaled",
    "series_resistance_scaled",
    "series_reactance_scaled",
    "shunt_conductance_scaled",
    "shunt_susceptance_scaled",
    "length_scaled",
)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required diagnostic input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _profile_rows(
    model: torch.nn.Module,
    dataset: dict,
    frequencies: np.ndarray,
    split_indices: dict[str, tuple[int, ...]],
) -> list[dict]:
    rows = []
    train_frequency_indices = split_indices["training"]
    test_frequency_indices = split_indices["test"]
    train_angle_count = len(ANGLE_CASES_DEG)

    for angle_index, angles in enumerate(ANGLE_CASES_DEG + (HELDOUT_ANGLE_DEG,)):
        for frequency_index, frequency_hz in enumerate(frequencies):
            features, targets = dataset[(angle_index, frequency_index)]
            prediction = _predict(model, features)
            if angle_index == train_angle_count:
                split = "heldout_angle"
            elif frequency_index in split_indices["validation"]:
                split = "validation_frequency"
            elif frequency_index in test_frequency_indices:
                split = "test_frequency"
            else:
                split = "training_frequency"
            metrics = _profile_metrics(features, targets, prediction)
            rows.append(
                {
                    "angle_case_deg": ",".join(f"{angle:g}" for angle in angles),
                    "frequency_hz": float(frequency_hz),
                    "split": split,
                    "profile_points": len(features),
                    **metrics,
                }
            )

    for angle_index in range(train_angle_count):
        x, y, interpolation = _frequency_interpolation(
            dataset,
            (angle_index,),
            test_frequency_indices,
            train_frequency_indices,
            frequencies,
        )
        cursor = 0
        for frequency_index in test_frequency_indices:
            length = len(dataset[(angle_index, frequency_index)][0])
            case_x = x[cursor : cursor + length]
            case_y = y[cursor : cursor + length]
            case_interpolation = interpolation[cursor : cursor + length]
            rows.append(
                {
                    "angle_case_deg": ",".join(
                        f"{angle:g}" for angle in ANGLE_CASES_DEG[angle_index]
                    ),
                    "frequency_hz": float(frequencies[frequency_index]),
                    "split": "test_frequency_interpolation",
                    "profile_points": length,
                    **_profile_metrics(case_x, case_y, case_interpolation),
                }
            )
            cursor += length
    return rows


def _residual_summary(model: torch.nn.Module, features: np.ndarray) -> dict:
    tensor = torch.from_numpy(features)
    with torch.enable_grad():
        residuals = telegrapher_residuals(model, tensor).detach().cpu().numpy()
    row_rms = np.sqrt(np.mean(residuals**2, axis=1))
    return {
        "pde_mse": float(np.mean(residuals**2)),
        "row_rms_quantiles": {
            str(q): float(np.quantile(row_rms, q))
            for q in (0.5, 0.9, 0.95, 0.99, 1.0)
        },
        "component_rms": np.sqrt(np.mean(residuals**2, axis=0)).tolist(),
    }


def _boundary_summary(
    model: torch.nn.Module, case_features: np.ndarray
) -> dict:
    with torch.no_grad():
        residuals = boundary_residuals(
            model, torch.from_numpy(case_features)
        ).cpu().numpy()
    row_rms = np.sqrt(np.mean(residuals**2, axis=1))
    return {
        "boundary_mse": float(np.mean(residuals**2)),
        "row_rms_median": float(np.median(row_rms)),
        "row_rms_p95": float(np.quantile(row_rms, 0.95)),
        "row_rms_max": float(np.max(row_rms)),
        "component_rms": np.sqrt(np.mean(residuals**2, axis=0)).tolist(),
    }


def _gradient_vector(loss: torch.Tensor, parameters) -> torch.Tensor:
    gradients = torch.autograd.grad(
        loss, parameters, allow_unused=True, retain_graph=False
    )
    return torch.cat(
        [
            gradient.detach().reshape(-1)
            for gradient in gradients
            if gradient is not None
        ]
    )


def _gradient_probe(
    model: torch.nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    boundary_x: np.ndarray,
    seed: int,
    pde_weight: float,
    boundary_weight: float,
    batch_size: int,
) -> dict:
    rng = np.random.default_rng(seed)
    batch_indices = rng.integers(
        0, len(train_x), size=min(batch_size, len(train_x))
    )
    batch_x = torch.from_numpy(train_x[batch_indices])
    batch_y = torch.from_numpy(train_y[batch_indices])
    collocation = batch_x.detach().clone()
    torch.manual_seed(seed)
    collocation[:, 0] = torch.rand(len(collocation))
    boundary_tensor = torch.from_numpy(boundary_x)
    parameters = tuple(model.parameters())

    data_term = (model(batch_x) - batch_y).square().mean()
    pde_term = pde_loss(model, collocation)
    boundary_term = boundary_loss(model, boundary_tensor)
    terms = {
        "data": (data_term, 1.0),
        "pde": (pde_term, pde_weight),
        "boundary": (boundary_term, boundary_weight),
    }
    gradients = {}
    result = {}
    for name, (term, weight) in terms.items():
        gradient = _gradient_vector(term, parameters)
        weighted_gradient = weight * gradient
        gradients[name] = weighted_gradient
        result[name] = {
            "raw_loss": float(term.detach()),
            "weight": weight,
            "weighted_loss": float(term.detach()) * weight,
            "raw_gradient_l2": float(torch.linalg.vector_norm(gradient)),
            "weighted_gradient_l2": float(
                torch.linalg.vector_norm(weighted_gradient)
            ),
        }

    pairwise_cosines = {}
    for left, right in (
        ("data", "pde"),
        ("data", "boundary"),
        ("pde", "boundary"),
    ):
        left_gradient = gradients[left]
        right_gradient = gradients[right]
        denominator = (
            torch.linalg.vector_norm(left_gradient)
            * torch.linalg.vector_norm(right_gradient)
        )
        pairwise_cosines[f"{left}_vs_{right}"] = (
            float(torch.dot(left_gradient, right_gradient) / denominator)
            if denominator > 0
            else None
        )
    result["weighted_gradient_cosines"] = pairwise_cosines
    result["fixed_probe"] = {
        "seed": seed,
        "data_batch_rows": len(batch_x),
        "boundary_cases": len(boundary_tensor),
        "pde_collocation_rows": len(collocation),
        "configured_batch_size": batch_size,
        "note": (
            "A reproducible single-batch diagnostic, not an optimizer step "
            "or a full-epoch gradient average."
        ),
    }
    return result


def _scaled_feature_coverage(
    train_x: np.ndarray, heldout_angle_x: np.ndarray
) -> list[dict]:
    scales = np.asarray(FEATURE_INPUT_SCALES, dtype=np.float64)
    train = train_x / scales
    heldout = heldout_angle_x / scales
    rows = []
    for index, name in enumerate(FEATURE_NAMES):
        train_min = float(np.min(train[:, index]))
        train_max = float(np.max(train[:, index]))
        heldout_values = heldout[:, index]
        rows.append(
            {
                "feature": name,
                "train_min": train_min,
                "train_max": train_max,
                "heldout_angle_min": float(np.min(heldout_values)),
                "heldout_angle_max": float(np.max(heldout_values)),
                "heldout_fraction_outside_marginal_train_range": float(
                    np.mean(
                        (heldout_values < train_min)
                        | (heldout_values > train_max)
                    )
                ),
            }
        )
    return rows


def _openems_loss_diagnostics() -> dict:
    history = _read_json(OPENEMS_RUN / "training_history.json")
    metrics = _read_json(OPENEMS_RUN / "openems_radiated_pinn_metrics.json")
    weights = metrics["training"]
    epochs_to_report = {1, 576, 601, weights["best_epoch"], 1200}
    rows = []
    for row in history:
        if row["epoch"] in epochs_to_report:
            weighted_pde = row["pde_loss"] * weights["pde_weight"]
            weighted_boundary = (
                row["boundary_loss"] * weights["boundary_weight"]
            )
            rows.append(
                {
                    **row,
                    "weighted_pde_loss": weighted_pde,
                    "weighted_boundary_loss": weighted_boundary,
                    "weighted_total_loss": (
                        row["training_data_loss"]
                        + weighted_pde
                        + weighted_boundary
                    ),
                }
            )
    return {
        "metrics": metrics,
        "sampled_history_rows": rows,
        "history_note": (
            "History losses are stochastic mini-batch snapshots. Weighted "
            "losses are reconstructed from the logged raw terms and saved "
            "weights; gradient norms were not recorded for this run."
        ),
    }


def _diagnose_openems_checkpoint(seed: int) -> dict:
    metrics = _read_json(OPENEMS_RUN / "openems_radiated_pinn_metrics.json")
    profile_csv = ROOT / metrics["source_csv"]
    metadata_path = _default_metadata_path(profile_csv)
    frequencies, positions, features, targets, _ = _read_openems_profiles(
        profile_csv, metadata_path, loss_model="lossless"
    )
    train_indices, validation_indices, test_indices = _frequency_splits(
        len(frequencies)
    )
    split_indices = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    split_arrays = {}
    for split_name, indices in split_indices.items():
        split_arrays[split_name] = (
            features[indices].reshape(-1, features.shape[-1]),
            targets[indices].reshape(-1, targets.shape[-1]),
        )

    model = RadiatedWirePINN(
        width=metrics["training"]["width"],
        hidden_layers=metrics["training"]["hidden_layers"],
    )
    model.load_state_dict(
        torch.load(
            OPENEMS_RUN / "openems_radiated_pinn.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()
    boundary_x = features[train_indices, 0, :]
    train_x, train_y = split_arrays["train"]
    result = {
        "source_profile_csv": str(profile_csv.relative_to(ROOT)),
        "frequency_hz": frequencies.tolist(),
        "training_frequency_hz": frequencies[train_indices].tolist(),
        "validation_frequency_hz": frequencies[validation_indices].tolist(),
        "test_frequency_hz": frequencies[test_indices].tolist(),
        "profile_positions_m": positions.tolist(),
        "profiles_per_frequency": len(positions),
        "train_rows": len(train_x),
        "train_profiles": len(train_indices),
        "inference_metrics": metrics,
        "splits": {},
        "pde_residuals": {},
        "boundary_residuals": {},
    }
    for split_name, (split_x, split_y) in split_arrays.items():
        prediction = _predict(model, split_x)
        result["splits"][split_name] = {
            "supervised_component_mse": float(
                np.mean((prediction - split_y) ** 2)
            ),
            "rows": len(split_x),
            "frequencies": len(split_x) // len(positions),
        }
        result["pde_residuals"][split_name] = _residual_summary(model, split_x)
        case_features = features[split_indices[split_name], 0, :]
        result["boundary_residuals"][split_name] = _boundary_summary(
            model, case_features
        )
    result["loss_gradient_probe"] = _gradient_probe(
        model,
        train_x,
        train_y,
        boundary_x,
        seed,
        metrics["training"]["pde_weight"],
        metrics["training"]["boundary_weight"],
        batch_size=32,
    )
    return result


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def diagnose(output_dir: Path) -> dict:
    metrics = _read_json(SOURCE_RUN / "radiated_source_pinn_metrics.json")
    line_model = metrics["line_model"]
    line = WireOverGround(
        length_m=line_model["length_m"],
        height_m=line_model["height_m"],
        radius_m=line_model["wire_radius_m"],
        left_load_ohm=line_model["load_ohm"],
        right_load_ohm=line_model["load_ohm"],
        loss_model=line_model["loss_model"],
    )
    frequencies = np.asarray(
        line_model["frequency_points_hz"], dtype=np.float64
    )
    positions = np.linspace(
        0.0, 1.0, line_model["profile_points"], dtype=np.float64
    )
    dataset = _build_dataset(frequencies, positions, line)
    split_indices = {
        key: tuple(value)
        for key, value in metrics["split"].items()
        if key.endswith("_frequency_indices")
    }
    split_indices = {
        key.removesuffix("_frequency_indices"): value
        for key, value in split_indices.items()
    }
    train_angles = tuple(range(len(ANGLE_CASES_DEG)))
    split_definitions = {
        "train": (train_angles, split_indices["training"]),
        "validation": (train_angles, split_indices["validation"]),
        "test": (train_angles, split_indices["test"]),
        "heldout_angle": (
            (len(ANGLE_CASES_DEG),),
            tuple(range(len(frequencies))),
        ),
    }
    split_arrays = {}
    for split_name, (angles, frequency_indices) in split_definitions.items():
        split_arrays[split_name] = _stack_cases(
            dataset, angles, frequency_indices
        )

    boundary_cases = []
    for angle_index in train_angles:
        for frequency_index in split_indices["training"]:
            boundary_cases.append(dataset[(angle_index, frequency_index)][0][[0]])
    boundary_x = np.concatenate(boundary_cases)

    seed = 2026
    output = {
        "source_artifacts": {
            "metrics": str(
                (SOURCE_RUN / "radiated_source_pinn_metrics.json").relative_to(
                    ROOT
                )
            ),
            "phase_checkpoints": {},
            "openems_metrics": str(
                (OPENEMS_RUN / "openems_radiated_pinn_metrics.json").relative_to(
                    ROOT
                )
            ),
        },
        "training_coverage": {
            "frequencies_hz": frequencies.tolist(),
            "training_frequency_hz": frequencies[
                list(split_indices["training"])
            ].tolist(),
            "validation_frequency_hz": frequencies[
                list(split_indices["validation"])
            ].tolist(),
            "test_frequency_hz": frequencies[
                list(split_indices["test"])
            ].tolist(),
            "training_angle_cases_deg": [list(x) for x in ANGLE_CASES_DEG],
            "heldout_angle_case_deg": list(HELDOUT_ANGLE_DEG),
            "profile_points_per_case": len(positions),
            "profile_spacing_m": line.length_m / (len(positions) - 1),
            "training_profiles": (
                len(train_angles) * len(split_indices["training"])
            ),
            "training_supervised_rows": len(split_arrays["train"][0]),
            "physics_epochs": metrics["training"]["epochs"]
            - metrics["training"]["pretrain_epochs"],
            "physics_collocation_rows_per_epoch_default": min(
                512, len(split_arrays["train"][0])
            ),
            "unique_training_angle_frequency_conditions": (
                len(train_angles) * len(split_indices["training"])
            ),
        },
        "phases": {},
        "scaled_feature_coverage": _scaled_feature_coverage(
            split_arrays["train"][0], split_arrays["heldout_angle"][0]
        ),
        "openems_training": _openems_loss_diagnostics(),
    }

    for phase in ("pretraining", "physics_finetuned"):
        checkpoint = SOURCE_RUN / f"radiated_source_pinn_{phase}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"required checkpoint is missing: {checkpoint}")
        model = RadiatedWirePINN(
            width=metrics["training"]["width"],
            hidden_layers=metrics["training"]["hidden_layers"],
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        output["source_artifacts"]["phase_checkpoints"][phase] = str(
            checkpoint.relative_to(ROOT)
        )

        phase_result = {"splits": {}, "pde_residuals": {}, "boundary_residuals": {}}
        for split_name, (features, targets) in split_arrays.items():
            prediction = _predict(model, features)
            phase_result["splits"][split_name] = {
                "profile_metrics_pooled": _profile_metrics(
                    features, targets, prediction
                ),
                "supervised_component_mse": float(
                    np.mean((prediction - targets) ** 2)
                ),
                "profiles": len(features) // len(positions),
                "rows": len(features),
            }
            phase_result["pde_residuals"][split_name] = _residual_summary(
                model, features
            )
            case_features = features[:: len(positions)]
            phase_result["boundary_residuals"][split_name] = (
                _boundary_summary(model, case_features)
            )

        phase_result["loss_gradient_probe"] = _gradient_probe(
            model,
            split_arrays["train"][0],
            split_arrays["train"][1],
            boundary_x,
            seed,
            metrics["training"]["pde_weight"],
            metrics["training"]["boundary_weight"],
            batch_size=512,
        )
        phase_result["per_case_metrics"] = _profile_rows(
            model, dataset, frequencies, split_indices
        )
        output["phases"][phase] = phase_result

    output["openems_saved_checkpoint"] = _diagnose_openems_checkpoint(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "diagnostics.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    for phase, result in output["phases"].items():
        _write_rows(
            output_dir / f"{phase}_per_case_metrics.csv",
            result["per_case_metrics"],
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_root_cause_diagnostics"),
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    result = diagnose(output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "phase_names": list(result["phases"]),
                "training_profiles": result["training_coverage"][
                    "training_profiles"
                ],
                "train_validation_relative_l2": {
                    phase: {
                        split: values["profile_metrics_pooled"][
                            "mean_profile_relative_l2"
                        ]
                        for split, values in phase_result["splits"].items()
                    }
                    for phase, phase_result in result["phases"].items()
                },
                "training_gradient_norms": {
                    phase: {
                        name: term["weighted_gradient_l2"]
                        for name, term in phase_result[
                            "loss_gradient_probe"
                        ].items()
                        if isinstance(term, dict) and "weighted_gradient_l2" in term
                    }
                    for phase, phase_result in result["phases"].items()
                },
                "openems_saved_checkpoint_gradient_norms": {
                    name: term["weighted_gradient_l2"]
                    for name, term in result["openems_saved_checkpoint"][
                        "loss_gradient_probe"
                    ].items()
                    if isinstance(term, dict) and "weighted_gradient_l2" in term
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
