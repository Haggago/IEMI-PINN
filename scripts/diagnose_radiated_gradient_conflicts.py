#!/usr/bin/env python3
"""Probe multi-batch data/PDE/boundary gradients at saved validation models."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from iemi_pinn.field_to_line import WireOverGround
from iemi_pinn.radiated_experiments import ENCODING_VARIANTS, ExperimentRadiatedWirePINN
from iemi_pinn.radiated_pinn import (
    RadiatedWirePINN,
    boundary_residuals,
    telegrapher_residuals,
)
from scripts.run_radiated_baselines import (
    ANGLE_CASES_DEG,
    FREQUENCY_POINTS,
    PROFILE_POINTS,
    TEST_FREQUENCY_INDICES,
    VALIDATION_FREQUENCY_INDICES,
    _build_profiles,
    _gradient_cosine,
    _gradient_norm,
    _stack_profiles,
)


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


def _load_model(
    method: str,
    seed: int,
    baseline_dir: Path,
    ablation_dir: Path,
    train_features: np.ndarray,
) -> tuple[torch.nn.Module, Path, str]:
    if method in {"pinn", "supervised"}:
        checkpoint = (
            baseline_dir
            / method
            / f"seed_{seed}"
            / "best_validation_model.pt"
        )
        variant = "baseline"
    else:
        checkpoint = (
            ablation_dir
            / "ablations"
            / method
            / f"seed_{seed}"
            / "best_validation_model.pt"
        )
        variant = method
    if variant in ENCODING_VARIANTS:
        model = ExperimentRadiatedWirePINN(
            variant, train_features, width=64, hidden_layers=4
        )
    else:
        model = RadiatedWirePINN(width=64, hidden_layers=4)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    return model, checkpoint, variant


def _probe_model(
    model: torch.nn.Module,
    variant: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    boundary_x: np.ndarray,
    seed: int,
    batch_count: int,
    batch_size: int,
    pde_weight: float,
    boundary_weight: float,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train_x_tensor = torch.from_numpy(train_x)
    train_y_tensor = torch.from_numpy(train_y)
    boundary_tensor = torch.from_numpy(boundary_x)
    channel_scales = torch.from_numpy(
        np.maximum(train_y.std(axis=0), 1e-8).astype(np.float32)
    )
    parameters = tuple(model.parameters())
    rows = []
    for batch_index in range(batch_count):
        indices = rng.integers(
            0, len(train_x_tensor), size=min(batch_size, len(train_x_tensor))
        )
        batch_x = train_x_tensor[indices]
        batch_y = train_y_tensor[indices]
        collocation = batch_x.detach().clone()
        collocation[:, 0] = torch.rand(len(collocation))
        data_prediction = model(batch_x)
        if variant == "channel_standardized_loss":
            data_loss = torch.mean(
                ((data_prediction - batch_y) / channel_scales) ** 2
            )
        else:
            data_loss = torch.mean((data_prediction - batch_y) ** 2)
        pde_loss = telegrapher_residuals(model, collocation).square().mean()
        bc_loss = boundary_residuals(
            model, boundary_tensor
        ).square().mean()
        data_gradients = torch.autograd.grad(
            data_loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        pde_gradients = torch.autograd.grad(
            pde_weight * pde_loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        boundary_gradients = torch.autograd.grad(
            boundary_weight * bc_loss,
            parameters,
            allow_unused=True,
        )
        rows.append(
            {
                "batch_index": batch_index,
                "data_gradient_norm": float(_gradient_norm(data_gradients)),
                "weighted_pde_gradient_norm": float(
                    _gradient_norm(pde_gradients)
                ),
                "weighted_boundary_gradient_norm": float(
                    _gradient_norm(boundary_gradients)
                ),
                "data_pde_cosine": float(
                    _gradient_cosine(data_gradients, pde_gradients)
                ),
                "data_boundary_cosine": float(
                    _gradient_cosine(data_gradients, boundary_gradients)
                ),
                "pde_boundary_cosine": float(
                    _gradient_cosine(pde_gradients, boundary_gradients)
                ),
                "data_loss": float(data_loss.detach()),
                "raw_pde_loss": float(pde_loss.detach()),
                "raw_boundary_loss": float(bc_loss.detach()),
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
        default=Path("outputs/radiated_pinn_controlled_analysis"),
    )
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.batches < 2 or args.batch_size < 1:
        parser.error("batches must be >= 2 and batch size must be positive")

    frequencies = np.linspace(300e6, 1.5e9, FREQUENCY_POINTS)
    training_indices = tuple(
        index
        for index in range(FREQUENCY_POINTS)
        if index not in VALIDATION_FREQUENCY_INDICES
        and index not in TEST_FREQUENCY_INDICES
    )
    positions = np.linspace(0.0, 1.0, PROFILE_POINTS)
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
        training_indices,
    )
    train_x, train_y, _ = _stack_profiles(
        profiles, tuple(range(len(ANGLE_CASES_DEG))), training_indices
    )
    boundary_x = np.stack(
        [
            profiles[(angle_index, frequency_index)][0][0]
            for angle_index in range(len(ANGLE_CASES_DEG))
            for frequency_index in training_indices
        ]
    )

    methods = (
        "pinn",
        "supervised",
        "siren",
        "zscore",
        "pcgrad_pde",
        "pcgrad_boundary",
        "adaptive_pde",
        "adaptive_collocation",
        "channel_standardized_loss",
    )
    detailed_rows = []
    summary_rows = []
    for method in methods:
        for seed in (2026, 2027, 2028):
            model, checkpoint, variant = _load_model(
                method,
                seed,
                args.baseline_dir,
                args.ablation_dir,
                train_x,
            )
            model.eval()
            rows = _probe_model(
                model,
                variant,
                train_x,
                train_y,
                boundary_x,
                seed=seed + 100_000,
                batch_count=args.batches,
                batch_size=args.batch_size,
                pde_weight=0.001,
                boundary_weight=0.1,
            )
            for row in rows:
                detailed_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "checkpoint": str(checkpoint),
                        **row,
                    }
                )
            summary = {
                "method": method,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "probe_batches": args.batches,
            }
            for key in rows[0]:
                if key == "batch_index":
                    continue
                values = np.asarray([row[key] for row in rows], dtype=float)
                summary[f"{key}_mean"] = float(np.mean(values))
                summary[f"{key}_std"] = float(np.std(values, ddof=1))
            summary["fraction_data_pde_cosine_negative"] = float(
                np.mean([row["data_pde_cosine"] < 0 for row in rows])
            )
            summary["fraction_data_boundary_cosine_negative"] = float(
                np.mean([row["data_boundary_cosine"] < 0 for row in rows])
            )
            summary_rows.append(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(args.output_dir / "gradient_conflict_batches.csv", detailed_rows)
    _write_rows(args.output_dir / "gradient_conflict_summary.csv", summary_rows)
    metadata = {
        "test_set_accessed": False,
        "heldout_angle_accessed": False,
        "training_frequency_indices": list(training_indices),
        "random_batch_seed": "model seed + 100000",
        "physics_loss_weights": {"pde": 0.001, "boundary": 0.1},
        "note": (
            "Gradient norms and cosine similarities are evaluated across "
            "independent fixed-seed batches at validation-selected checkpoints; "
            "they are diagnostics, not optimizer updates."
        ),
    }
    (args.output_dir / "gradient_conflict_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
