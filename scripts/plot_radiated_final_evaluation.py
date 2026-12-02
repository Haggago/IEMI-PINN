#!/usr/bin/env python3
"""Plot final grouped generalization scores from the saved per-profile CSV."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = (
    "pinn",
    "supervised",
    "siren",
    "zscore",
    "interpolation_linear",
    "interpolation_cubic",
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _group_values(
    rows: list[dict[str, str]], split: str, metric: str
) -> dict[tuple[str, int], tuple[float, float]]:
    per_run: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in rows:
        method = row["method"]
        if (
            row["split"] != split
            or method not in METHODS
            or not row.get(metric)
        ):
            continue
        frequency_mhz = int(round(float(row["frequency_hz"]) / 1e6))
        per_run[(method, row["run_id"], frequency_mhz)].append(
            float(row[metric])
        )

    across_runs: dict[tuple[str, int], list[float]] = defaultdict(list)
    for (method, _run_id, frequency), values in per_run.items():
        across_runs[(method, frequency)].append(float(np.mean(values)))
    output = {}
    for key, values in across_runs.items():
        output[key] = (
            float(np.mean(values)),
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        )
    return output


def _plot_panel(
    axis: plt.Axes,
    values: dict[tuple[str, int], tuple[float, float]],
    title: str,
    ylabel: str,
) -> None:
    colors = {
        "pinn": "#555555",
        "supervised": "#9467bd",
        "siren": "#ff7f0e",
        "zscore": "#1f77b4",
        "interpolation_linear": "#2ca02c",
        "interpolation_cubic": "#d62728",
    }
    labels = {
        "pinn": "PINN control",
        "supervised": "Supervised-only",
        "siren": "SIREN",
        "zscore": "Z-score inputs",
        "interpolation_linear": "Linear interpolation",
        "interpolation_cubic": "Cubic interpolation",
    }
    for method in METHODS:
        method_rows = sorted(
            (frequency, value)
            for (name, frequency), value in values.items()
            if name == method
        )
        if not method_rows:
            continue
        frequencies = np.asarray([item[0] for item in method_rows])
        means = np.asarray([item[1][0] for item in method_rows])
        deviations = np.asarray([item[1][1] for item in method_rows])
        axis.errorbar(
            frequencies,
            means,
            yerr=deviations,
            marker="o",
            linewidth=1.5,
            capsize=3,
            label=labels[method],
            color=colors[method],
        )
    axis.set_title(title)
    axis.set_xlabel("Frequency (MHz)")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, ncol=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "outputs/radiated_pinn_final_evaluation/per_profile_final.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_final_evaluation"),
    )
    args = parser.parse_args()
    rows = _read_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 1, figsize=(10, 9), constrained_layout=True)
    _plot_panel(
        axes[0],
        _group_values(rows, "unseen_frequencies", "mean_complex_relative_l2"),
        "Unseen frequencies on six training angle cases",
        "Macro complex relative L2 error",
    )
    _plot_panel(
        axes[1],
        _group_values(rows, "unseen_angle", "mean_complex_relative_l2"),
        "Held-out angle (45°, 0°, 90°) across all frequencies",
        "Complex relative L2 error",
    )
    figure.savefig(
        args.output_dir / "final_generalization_errors.png",
        dpi=180,
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    _plot_panel(
        axes[0, 0],
        _group_values(rows, "unseen_frequencies", "pde_residual_mse"),
        "Finite-difference PDE residual on unseen frequencies",
        "PDE residual MSE",
    )
    _plot_panel(
        axes[1, 0],
        _group_values(rows, "unseen_angle", "pde_residual_mse"),
        "Finite-difference PDE residual on held-out angle",
        "PDE residual MSE",
    )
    _plot_panel(
        axes[0, 1],
        _group_values(rows, "unseen_frequencies", "boundary_residual_mse"),
        "Boundary residual on unseen frequencies",
        "Boundary residual MSE",
    )
    _plot_panel(
        axes[1, 1],
        _group_values(rows, "unseen_angle", "boundary_residual_mse"),
        "Boundary residual on held-out angle",
        "Boundary residual MSE",
    )
    figure.savefig(
        args.output_dir / "final_physics_consistency.png",
        dpi=180,
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
