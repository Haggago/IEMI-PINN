#!/usr/bin/env python3
"""Summarize validation-only grouped radiated-PINN baseline and ablation runs."""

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
from iemi_pinn.radiated_pinn import RadiatedWirePINN
from scripts.run_radiated_baselines import (
    ANGLE_CASES_DEG,
    FREQUENCY_POINTS,
    PROFILE_POINTS,
    TEST_FREQUENCY_INDICES,
    VALIDATION_FREQUENCY_INDICES,
    _build_profiles,
    _predict,
    _residual_metrics,
    _stack_profiles,
)

METRICS = (
    "mean_complex_relative_l2",
    "voltage_complex_relative_l2",
    "voltage_magnitude_relative_l2",
    "voltage_phase_rmse_deg",
    "current_complex_relative_l2",
    "current_magnitude_relative_l2",
    "current_phase_rmse_deg",
    "pde_residual_mse",
    "boundary_residual_mse",
    "training_seconds",
    "inference_seconds_per_pass",
    "peak_process_rss_bytes",
)


def _read_metric_file(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _result_files(baseline_dir: Path, ablation_dir: Path):
    results: list[tuple[str, str, Path]] = []
    for kind in ("linear", "cubic"):
        results.append(
            (
                f"interpolation_{kind}",
                "deterministic",
                baseline_dir
                / "interpolations"
                / f"interpolation_{kind}"
                / "validation_metrics.json",
            )
        )
    for checkpoint in ("existing_pretraining", "existing_physics_finetuned"):
        results.append(
            (
                checkpoint,
                "historical_checkpoint",
                baseline_dir
                / "saved_checkpoints"
                / checkpoint
                / "validation_metrics.json",
            )
        )
    for method in ("pinn", "supervised"):
        for seed in (2026, 2027, 2028):
            results.append(
                (
                    method,
                    str(seed),
                    baseline_dir
                    / method
                    / f"seed_{seed}"
                    / "validation_metrics.json",
                )
            )
    for variant_dir in sorted((ablation_dir / "ablations").iterdir()):
        if not variant_dir.is_dir():
            continue
        for seed in (2026, 2027, 2028):
            results.append(
                (
                    variant_dir.name,
                    str(seed),
                    variant_dir
                    / f"seed_{seed}"
                    / "validation_metrics.json",
                )
            )
    missing = [str(path) for _, _, path in results if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing expected experiment results:\n" + "\n".join(missing)
        )
    return results


def _flatten_metrics(result: dict[str, Any]) -> dict[str, float]:
    aggregate = result["aggregate"]
    residuals = result["residuals"]
    values = {
        "mean_complex_relative_l2": aggregate[
            "macro_mean_profile_relative_l2"
        ],
        "voltage_complex_relative_l2": aggregate["voltage_macro_mean"][
            "complex_relative_l2"
        ],
        "voltage_magnitude_relative_l2": aggregate["voltage_macro_mean"][
            "magnitude_relative_l2"
        ],
        "voltage_phase_rmse_deg": aggregate["voltage_macro_mean"][
            "phase_rmse_deg"
        ],
        "current_complex_relative_l2": aggregate["current_macro_mean"][
            "complex_relative_l2"
        ],
        "current_magnitude_relative_l2": aggregate["current_macro_mean"][
            "magnitude_relative_l2"
        ],
        "current_phase_rmse_deg": aggregate["current_macro_mean"][
            "phase_rmse_deg"
        ],
        "pde_residual_mse": residuals["pde_residual_mse"],
        "boundary_residual_mse": residuals["boundary_residual_mse"],
        "inference_seconds_per_pass": result["inference_seconds_per_pass"],
    }
    for key in ("training_seconds", "peak_process_rss_bytes"):
        if key in result:
            values[key] = result[key]
    return values


def _recompute_neural_residuals(
    baseline_dir: Path, ablation_dir: Path
) -> dict[tuple[str, str], dict[str, Any]]:
    root = Path(__file__).resolve().parents[1]
    frequencies = np.linspace(300e6, 1.5e9, FREQUENCY_POINTS)
    positions = np.linspace(0.0, 1.0, PROFILE_POINTS)
    training_indices = tuple(
        index
        for index in range(FREQUENCY_POINTS)
        if index not in VALIDATION_FREQUENCY_INDICES
        and index not in TEST_FREQUENCY_INDICES
    )
    generation_indices = tuple(
        sorted(set(training_indices + VALIDATION_FREQUENCY_INDICES))
    )
    profiles = _build_profiles(
        WireOverGround(
            length_m=1.0,
            height_m=0.01,
            radius_m=0.001,
            left_load_ohm=50.0,
            right_load_ohm=50.0,
            loss_model="lossless",
        ),
        frequencies,
        positions,
        generation_indices,
    )
    train_profiles = {
        key: value
        for key, value in profiles.items()
        if key[1] in training_indices
    }
    validation_profiles = {
        key: value
        for key, value in profiles.items()
        if key[1] in VALIDATION_FREQUENCY_INDICES
    }
    train_x, _, _ = _stack_profiles(
        train_profiles, tuple(range(len(ANGLE_CASES_DEG))), training_indices
    )
    val_x, _, val_metadata = _stack_profiles(
        validation_profiles,
        tuple(range(len(ANGLE_CASES_DEG))),
        VALIDATION_FREQUENCY_INDICES,
    )

    checkpoint_paths: list[tuple[str, str, Path, str]] = []
    for method in ("pinn", "supervised"):
        for seed in (2026, 2027, 2028):
            checkpoint_paths.append(
                (
                    method,
                    str(seed),
                    baseline_dir / method / f"seed_{seed}"
                    / "best_validation_model.pt",
                    "baseline",
                )
            )
    for checkpoint_name in (
        "existing_pretraining",
        "existing_physics_finetuned",
    ):
        checkpoint_paths.append(
            (
                checkpoint_name,
                "historical_checkpoint",
                root
                / "outputs/radiated_source_pinn_phase_comparison"
                / (
                    "radiated_source_pinn_pretraining.pt"
                    if checkpoint_name == "existing_pretraining"
                    else "radiated_source_pinn_physics_finetuned.pt"
                ),
                "baseline",
            )
        )
    for variant_dir in sorted((ablation_dir / "ablations").iterdir()):
        if not variant_dir.is_dir():
            continue
        for seed in (2026, 2027, 2028):
            checkpoint_paths.append(
                (
                    variant_dir.name,
                    str(seed),
                    variant_dir / f"seed_{seed}"
                    / "best_validation_model.pt",
                    variant_dir.name,
                )
            )

    output = {}
    for method, run_id, checkpoint, variant in checkpoint_paths:
        if variant not in ENCODING_VARIANTS:
            model = RadiatedWirePINN(width=64, hidden_layers=4)
        else:
            model = ExperimentRadiatedWirePINN(
                variant, train_x, width=64, hidden_layers=4
            )
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        predictions = _predict(model, val_x)
        output[(method, run_id)] = _residual_metrics(
            val_x, predictions, val_metadata
        )
    return output


def _profile_map(result: dict[str, Any]) -> dict[tuple[str, int], float]:
    return {
        (
            profile["angle_case_deg"],
            int(round(profile["frequency_hz"] / 1e6) * 1e6),
        ): float(profile["mean_complex_relative_l2"])
        for profile in result["per_profile"]
    }


def _bootstrap_paired_difference(
    method_profiles: dict[str, dict[tuple[str, int], float]],
    reference_profiles: dict[str, dict[tuple[str, int], float]],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float]:
    shared_seeds = sorted(set(method_profiles) & set(reference_profiles))
    if not shared_seeds:
        raise ValueError("No paired seeds are available for the comparison")
    keys = sorted(
        set.intersection(
            *(set(method_profiles[item]) & set(reference_profiles[item])
              for item in shared_seeds)
        )
    )
    frequency_groups = sorted({key[1] for key in keys})
    angle_groups = sorted({key[0] for key in keys})
    if not frequency_groups or not angle_groups:
        raise ValueError("No paired validation profile groups were found")

    def mean_difference(seeds: list[str], frequencies: list[int]) -> float:
        differences = [
            method_profiles[run_seed][(angle, frequency)]
            - reference_profiles[run_seed][(angle, frequency)]
            for run_seed in seeds
            for frequency in frequencies
            for angle in angle_groups
        ]
        return float(np.mean(differences))

    point = mean_difference(shared_seeds, frequency_groups)
    rng = np.random.default_rng(seed)
    draws = np.empty(bootstrap_samples, dtype=np.float64)
    for index in range(bootstrap_samples):
        sampled_seeds = rng.choice(
            shared_seeds, size=len(shared_seeds), replace=True
        ).tolist()
        sampled_frequencies = rng.choice(
            frequency_groups, size=len(frequency_groups), replace=True
        ).tolist()
        draws[index] = mean_difference(
            sampled_seeds, sampled_frequencies
        )
    return {
        "paired_mean_difference": point,
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "frequency_group_count": len(frequency_groups),
        "seed_count": len(shared_seeds),
        "angle_profile_count_per_frequency": len(angle_groups),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
        default=Path("outputs/radiated_pinn_controlled_analysis"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")

    files = _result_files(args.baseline_dir, args.ablation_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    uniform_residuals = _recompute_neural_residuals(
        args.baseline_dir, args.ablation_dir
    )
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    summary_rows = []
    profile_rows = []
    residual_rows = []
    for method, run_id, path in files:
        result = _read_metric_file(path)
        residual_key = (method, run_id)
        if residual_key in uniform_residuals:
            result["residuals"] = uniform_residuals[residual_key]
            residual_rows.append(
                {
                    "method": method,
                    "run_id": run_id,
                    **result["residuals"],
                }
            )
        loaded.setdefault(method, {})[run_id] = result
        flattened = _flatten_metrics(result)
        for metric, value in flattened.items():
            summary_rows.append(
                {
                    "method": method,
                    "run_id": run_id,
                    "metric": metric,
                    "value": value,
                }
            )
        for profile in result["per_profile"]:
            profile_rows.append(
                {
                    "method": method,
                    "run_id": run_id,
                    "angle_case_deg": profile["angle_case_deg"],
                    "frequency_hz": int(round(profile["frequency_hz"])),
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
                }
            )

    grouped_summary = []
    for method, runs in loaded.items():
        metrics = [_flatten_metrics(result) for result in runs.values()]
        for metric in METRICS:
            available = [row[metric] for row in metrics if metric in row]
            if not available:
                continue
            grouped_summary.append(
                {
                    "method": method,
                    "metric": metric,
                    "run_count": len(available),
                    "mean": float(np.mean(available)),
                    "sample_std": (
                        float(np.std(available, ddof=1))
                        if len(available) > 1
                        else 0.0
                    ),
                    "min": float(np.min(available)),
                    "max": float(np.max(available)),
                }
            )

    def maps_for(method: str) -> dict[str, dict[tuple[str, int], float]]:
        return {
            run_id: _profile_map(result)
            for run_id, result in loaded[method].items()
            if run_id in {"2026", "2027", "2028", "deterministic"}
        }

    paired_rows = []
    references = {
        "pinn": maps_for("pinn"),
        "cubic": maps_for("interpolation_cubic"),
        "linear": maps_for("interpolation_linear"),
    }
    for method in loaded:
        if method in {
            "pinn",
            "existing_pretraining",
            "existing_physics_finetuned",
        } or method.startswith("interpolation_"):
            continue
        method_map = maps_for(method)
        for reference_name, reference_map in references.items():
            if reference_name in {"cubic", "linear"}:
                repeated_reference = {
                    run_id: reference_map["deterministic"]
                    for run_id in method_map
                }
            else:
                repeated_reference = reference_map
            difference = _bootstrap_paired_difference(
                method_map,
                repeated_reference,
                args.bootstrap_samples,
                seed=414,
            )
            paired_rows.append(
                {
                    "method": method,
                    "reference": reference_name,
                    **difference,
                }
            )

    _write_csv(args.output_dir / "run_metrics_long.csv", summary_rows)
    _write_csv(args.output_dir / "per_profile_validation_long.csv", profile_rows)
    _write_csv(args.output_dir / "summary_by_method.csv", grouped_summary)
    _write_csv(
        args.output_dir / "uniform_grid_neural_residuals.csv",
        residual_rows,
    )
    _write_csv(
        args.output_dir / "paired_cluster_bootstrap_differences.csv",
        paired_rows,
    )
    metadata = {
        "split": "training and validation frequency groups only",
        "test_set_accessed": False,
        "heldout_angle_accessed": False,
        "profile_metric": (
            "Macro mean of per-profile arithmetic mean of voltage and current "
            "complex relative L2 errors."
        ),
        "pde_residual_comparison": (
            "Neural checkpoints were re-evaluated with second-order finite "
            "differences on the same 33-point validation profiles used for "
            "interpolation. Training-history PDE curves remain the original "
            "autodiff residuals."
        ),
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resampling_units": [
                "random seed",
                "validation frequency group, retaining all six angles",
            ],
            "seed": 414,
            "interpretation": (
                "Descriptive uncertainty intervals only: three seeds and four "
                "frequency groups are too few for strong inferential claims."
            ),
        },
        "methods": sorted(loaded),
    }
    (args.output_dir / "analysis_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
