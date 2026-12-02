#!/usr/bin/env python3
"""Final grouped test evaluation for validation-selected radiated PINNs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from iemi_pinn.field_to_line import WireOverGround
from iemi_pinn.radiated_experiments import (
    ENCODING_VARIANTS,
    ExperimentRadiatedWirePINN,
)
from iemi_pinn.radiated_pinn import (
    RadiatedWirePINN,
    build_case_features,
    build_profile_targets,
)
from scripts.run_radiated_baselines import (
    ABLATION_VARIANTS,
    ANGLE_CASES_DEG,
    FREQUENCY_POINTS,
    PROFILE_POINTS,
    TEST_FREQUENCY_INDICES,
    VALIDATION_FREQUENCY_INDICES,
    _aggregate_records,
    _build_profiles,
    _evaluate_predictions,
    _interpolation_predictions,
    _numpy_boundary_residuals,
    _numpy_pde_residuals,
    _stack_profiles,
    _time_prediction,
)
from scripts.summarize_radiated_experiments import (
    _bootstrap_paired_difference,
    _profile_map,
)

HELDOUT_ANGLE_DEG = (45.0, 0.0, 90.0)
SEEDS = (2026, 2027, 2028)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _attach_profile_residuals(
    result: dict[str, Any],
    features: np.ndarray,
    predictions: np.ndarray,
) -> None:
    for index, profile in enumerate(result["per_profile"]):
        start = index * PROFILE_POINTS
        stop = start + PROFILE_POINTS
        pde = _numpy_pde_residuals(features[start:stop], predictions[start:stop])
        boundary = _numpy_boundary_residuals(
            features[start:stop], predictions[start:stop]
        )
        row_rms = np.sqrt(np.mean(pde**2, axis=1))
        profile["pde_residual_mse"] = float(np.mean(pde**2))
        profile["pde_residual_row_rms_p95"] = float(np.quantile(row_rms, 0.95))
        profile["boundary_residual_mse"] = float(np.mean(boundary**2))


def _stack_heldout_angle(
    profiles: dict[int, tuple[np.ndarray, np.ndarray]],
    frequency_indices: tuple[int, ...],
    frequencies: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    features, targets, metadata = [], [], []
    for frequency_index in frequency_indices:
        case_features, case_targets = profiles[frequency_index]
        features.append(case_features)
        targets.append(case_targets)
        metadata.append(
            {
                "angle_case_deg": ",".join(
                    str(int(value)) for value in HELDOUT_ANGLE_DEG
                ),
                "frequency_hz": float(frequencies[frequency_index]),
                "angle_index": len(ANGLE_CASES_DEG),
                "frequency_index": frequency_index,
            }
        )
    return np.concatenate(features), np.concatenate(targets), metadata


def _training_frequency_indices() -> tuple[int, ...]:
    return tuple(
        index
        for index in range(FREQUENCY_POINTS)
        if index not in TEST_FREQUENCY_INDICES
        and index not in VALIDATION_FREQUENCY_INDICES
    )


def _load_selected_models(
    baseline_dir: Path,
    ablation_dir: Path,
    train_features: np.ndarray,
) -> list[tuple[str, str, torch.nn.Module, Path, dict[str, Any] | None]]:
    root = Path(__file__).resolve().parents[1]
    loaded = []

    def add(
        method: str,
        run_id: str,
        checkpoint: Path,
        variant: str,
        config_path: Path | None,
    ) -> None:
        model = (
            ExperimentRadiatedWirePINN(
                variant, train_features, width=64, hidden_layers=4
            )
            if variant in ENCODING_VARIANTS
            else RadiatedWirePINN(width=64, hidden_layers=4)
        )
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        model.eval()
        config = _read_json(config_path) if config_path else None
        loaded.append((method, run_id, model, checkpoint, config))

    for method in ("pinn", "supervised"):
        for seed in SEEDS:
            run_dir = baseline_dir / method / f"seed_{seed}"
            add(
                method,
                str(seed),
                run_dir / "best_validation_model.pt",
                "baseline",
                run_dir / "config.json",
            )
    for variant in ABLATION_VARIANTS:
        for seed in SEEDS:
            run_dir = (
                ablation_dir
                / "ablations"
                / variant
                / f"seed_{seed}"
            )
            add(
                variant,
                str(seed),
                run_dir / "best_validation_model.pt",
                variant,
                run_dir / "config.json",
            )
    saved_root = root / "outputs/radiated_source_pinn_phase_comparison"
    for method, checkpoint_name in (
        ("existing_pretraining", "radiated_source_pinn_pretraining.pt"),
        (
            "existing_physics_finetuned",
            "radiated_source_pinn_physics_finetuned.pt",
        ),
    ):
        add(
            method,
            "historical_checkpoint",
            saved_root / checkpoint_name,
            "baseline",
            None,
        )
    return loaded


def _bootstrap_differences(
    results: dict[tuple[str, str, str], dict[str, Any]],
    comparison: str,
    split_name: str,
    references: tuple[str, ...],
    samples: int,
) -> list[dict[str, Any]]:
    methods = sorted(
        {
            method
            for method, _run_id, split in results
            if split == split_name and method not in references
        }
    )
    rows = []
    for method in methods:
        method_profiles = {
            run_id: _profile_map(result)
            for (current_method, run_id, current_split), result in results.items()
            if current_method == method and current_split == split_name
            and run_id in {"2026", "2027", "2028"}
        }
        for reference in references:
            reference_profiles = {
                run_id: _profile_map(result)
                for (current_method, run_id, current_split), result in results.items()
                if current_method == reference and current_split == split_name
                and run_id in {"2026", "2027", "2028"}
            }
            if not reference_profiles:
                deterministic = results.get(
                    (reference, "deterministic", split_name)
                )
                if deterministic is None:
                    continue
                one_map = _profile_map(deterministic)
                reference_profiles = {
                    run_id: one_map for run_id in method_profiles
                }
            if not method_profiles or not reference_profiles:
                continue
            difference = _bootstrap_paired_difference(
                method_profiles,
                reference_profiles,
                samples,
                seed=515,
            )
            rows.append(
                {
                    "split": split_name,
                    "method": method,
                    "reference": reference,
                    "comparison": comparison,
                    **difference,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_controlled_baselines"),
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_controlled_ablation_v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_final_evaluation"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(
            f"output directory is not empty: {args.output_dir}; "
            "choose a new --output-dir to preserve existing results"
        )

    frequencies = np.linspace(300e6, 1.5e9, FREQUENCY_POINTS)
    positions = np.linspace(0.0, 1.0, PROFILE_POINTS)
    train_indices = _training_frequency_indices()
    generation_indices = tuple(
        sorted(set(train_indices + TEST_FREQUENCY_INDICES))
    )
    line = WireOverGround(
        length_m=1.0,
        height_m=0.01,
        radius_m=0.001,
        left_load_ohm=50.0,
        right_load_ohm=50.0,
        loss_model="lossless",
    )
    known_angle_profiles = _build_profiles(
        line, frequencies, positions, generation_indices
    )
    train_profiles = {
        key: value
        for key, value in known_angle_profiles.items()
        if key[1] in train_indices
    }
    test_profiles = {
        key: value
        for key, value in known_angle_profiles.items()
        if key[1] in TEST_FREQUENCY_INDICES
    }
    train_features, _, _ = _stack_profiles(
        train_profiles, tuple(range(len(ANGLE_CASES_DEG))), train_indices
    )
    test_x, test_y, test_metadata = _stack_profiles(
        test_profiles,
        tuple(range(len(ANGLE_CASES_DEG))),
        TEST_FREQUENCY_INDICES,
    )
    heldout_angle_profiles = {}
    heldout_angles = tuple(np.deg2rad(HELDOUT_ANGLE_DEG))
    for frequency_index, frequency_hz in enumerate(frequencies):
        features = build_case_features(
            positions, float(frequency_hz), *heldout_angles, model=line
        )
        targets = build_profile_targets(
            float(frequency_hz),
            *heldout_angles,
            position_norm=positions,
            model=line,
        )
        heldout_angle_profiles[frequency_index] = (features, targets)
    heldout_x, heldout_y, heldout_metadata = _stack_heldout_angle(
        heldout_angle_profiles, tuple(range(FREQUENCY_POINTS)), frequencies
    )
    combo_indices = TEST_FREQUENCY_INDICES
    combo_x, combo_y, combo_metadata = _stack_heldout_angle(
        heldout_angle_profiles, combo_indices, frequencies
    )

    # Linear and cubic interpolation are computed only from training-frequency
    # targets; the held-out test frequencies are queried once at final scoring.
    interpolation = {}
    interpolation_profiles = {**train_profiles, **test_profiles}
    for kind in ("linear", "cubic"):
        interp_x, interp_y, interp_prediction, interp_metadata = (
            _interpolation_predictions(
                interpolation_profiles,
                frequencies,
                train_indices,
                TEST_FREQUENCY_INDICES,
                kind,
            )
        )
        interpolation[kind] = {
            "features": interp_x,
            "targets": interp_y,
            "predictions": interp_prediction,
            "metadata": interp_metadata,
        }

    loaded_models = _load_selected_models(
        args.baseline_dir, args.ablation_dir, train_features
    )
    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    flat_rows = []
    for method, run_id, model, checkpoint, config in loaded_models:
        for split_name, x, y, metadata in (
            ("unseen_frequencies", test_x, test_y, test_metadata),
            ("unseen_angle", heldout_x, heldout_y, heldout_metadata),
            (
                "unseen_frequency_angle",
                combo_x,
                combo_y,
                combo_metadata,
            ),
        ):
            predictions, inference_seconds = _time_prediction(model, x)
            result = _evaluate_predictions(
                method,
                x,
                y,
                predictions,
                metadata,
                inference_seconds,
            )
            _attach_profile_residuals(result, x, predictions)
            result.update(
                {
                    "run_id": run_id,
                    "split": split_name,
                    "checkpoint": str(checkpoint),
                    "training_seconds": (
                        config["runtime"]["training_seconds"]
                        if config and "runtime" in config
                        else None
                    ),
                    "peak_training_rss_bytes": (
                        config["runtime"]["peak_process_rss_bytes"]
                        if config and "runtime" in config
                        else None
                    ),
                }
            )
            results[(method, run_id, split_name)] = result
            for profile in result["per_profile"]:
                flat_rows.append(
                    {
                        "method": method,
                        "run_id": run_id,
                        "split": split_name,
                        "angle_case_deg": profile["angle_case_deg"],
                        "frequency_hz": profile["frequency_hz"],
                        "mean_complex_relative_l2": profile[
                            "mean_complex_relative_l2"
                        ],
                        "voltage_complex_relative_l2": profile["voltage"][
                            "complex_relative_l2"
                        ],
                        "voltage_magnitude_relative_l2": profile["voltage"][
                            "magnitude_relative_l2"
                        ],
                        "voltage_phase_rmse_deg": profile["voltage"][
                            "phase_rmse_deg"
                        ],
                        "current_complex_relative_l2": profile["current"][
                            "complex_relative_l2"
                        ],
                        "current_magnitude_relative_l2": profile["current"][
                            "magnitude_relative_l2"
                        ],
                        "current_phase_rmse_deg": profile["current"][
                            "phase_rmse_deg"
                        ],
                        "pde_residual_mse": profile["pde_residual_mse"],
                        "pde_residual_row_rms_p95": profile[
                            "pde_residual_row_rms_p95"
                        ],
                        "boundary_residual_mse": profile[
                            "boundary_residual_mse"
                        ],
                    }
                )

    for kind, prediction_data in interpolation.items():
        result = _evaluate_predictions(
            f"interpolation_{kind}",
            prediction_data["features"],
            prediction_data["targets"],
            prediction_data["predictions"],
            prediction_data["metadata"],
            inference_seconds=0.0,
        )
        _attach_profile_residuals(
            result,
            prediction_data["features"],
            prediction_data["predictions"],
        )
        result["run_id"] = "deterministic"
        result["split"] = "unseen_frequencies"
        results[(f"interpolation_{kind}", "deterministic", "unseen_frequencies")] = result
        for profile in result["per_profile"]:
            flat_rows.append(
                {
                    "method": f"interpolation_{kind}",
                    "run_id": "deterministic",
                    "split": "unseen_frequencies",
                    "angle_case_deg": profile["angle_case_deg"],
                    "frequency_hz": profile["frequency_hz"],
                    "mean_complex_relative_l2": profile[
                        "mean_complex_relative_l2"
                    ],
                    "voltage_complex_relative_l2": profile["voltage"][
                        "complex_relative_l2"
                    ],
                    "voltage_magnitude_relative_l2": profile["voltage"][
                        "magnitude_relative_l2"
                    ],
                    "voltage_phase_rmse_deg": profile["voltage"][
                        "phase_rmse_deg"
                    ],
                    "current_complex_relative_l2": profile["current"][
                        "complex_relative_l2"
                    ],
                    "current_magnitude_relative_l2": profile["current"][
                        "magnitude_relative_l2"
                    ],
                    "current_phase_rmse_deg": profile["current"][
                        "phase_rmse_deg"
                    ],
                    "pde_residual_mse": profile["pde_residual_mse"],
                    "pde_residual_row_rms_p95": profile[
                        "pde_residual_row_rms_p95"
                    ],
                    "boundary_residual_mse": profile[
                        "boundary_residual_mse"
                    ],
                }
            )

    summary = {}
    for (method, run_id, split_name), result in results.items():
        summary.setdefault(split_name, {}).setdefault(method, []).append(
            {
                "run_id": run_id,
                "aggregate": _aggregate_records(result["per_profile"]),
                "residuals": result["residuals"],
                "training_seconds": result.get("training_seconds"),
                "peak_training_rss_bytes": result.get(
                    "peak_training_rss_bytes"
                ),
                "inference_seconds_per_pass": result[
                    "inference_seconds_per_pass"
                ],
            }
        )

    paired_rows = []
    for split_name, references in (
        (
            "unseen_frequencies",
            ("pinn", "interpolation_cubic", "interpolation_linear"),
        ),
        ("unseen_angle", ("pinn",)),
        ("unseen_frequency_angle", ("pinn",)),
    ):
        paired_rows.extend(
            _bootstrap_differences(
                results,
                comparison="seed_and_frequency_cluster_bootstrap",
                split_name=split_name,
                references=references,
                samples=args.bootstrap_samples,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(args.output_dir / "per_profile_final.csv", flat_rows)
    _write_rows(
        args.output_dir / "paired_test_differences.csv", paired_rows
    )
    (args.output_dir / "final_test_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "purpose": (
            "Final evaluation of validation-selected checkpoints; no "
            "hyperparameters or checkpoints in this controlled experiment "
            "were selected using these scores."
        ),
        "training_frequency_indices": list(train_indices),
        "test_frequency_indices": list(TEST_FREQUENCY_INDICES),
        "heldout_angle_deg": list(HELDOUT_ANGLE_DEG),
        "test_set_accessed": True,
        "test_access_stage": "final_evaluation_only",
        "historical_test_exposure": (
            "The same test frequencies and held-out angle were reported in "
            "earlier repository diagnostics. They were not accessed by the "
            "new controlled training/validation runs, but this is not a "
            "pristine blinded test set."
        ),
        "interpolation_scope": (
            "Frequency interpolation is evaluated only on known training "
            "angles; it is undefined for the held-out angle because no "
            "same-angle training profiles exist."
        ),
        "unseen_excitation_configuration": (
            "No additional excitation configuration data were available."
        ),
        "phase_mask": (
            "Reference amplitude >= 5% of each profile maximum; low-amplitude "
            "phase samples excluded."
        ),
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resampling_units": [
                "random seed",
                "frequency group, retaining all angle profiles in that group",
            ],
            "seed": 515,
            "interpretation": (
                "Descriptive uncertainty intervals; there are only three "
                "seeds and four test-frequency groups for frequency scoring."
            ),
        },
    }
    (args.output_dir / "evaluation_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
