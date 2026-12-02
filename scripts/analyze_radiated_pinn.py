#!/usr/bin/env python3
"""Analyze recorded radiated-PINN metrics and generate diagnostic figures."""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REDUCED_METRICS = (
    ROOT
    / "outputs/radiated_source_pinn_phase_comparison/"
    / "radiated_source_pinn_metrics.json"
)
OPENEMS_METRICS = (
    ROOT
    / "outputs/openems_radiated_pinn_lambda12_t40_diagnostic/"
    / "openems_radiated_pinn_metrics.json"
)
OPENEMS_PREDICTIONS = (
    ROOT
    / "outputs/openems_radiated_pinn_lambda12_t40_diagnostic/"
    / "heldout_predictions.csv"
)
TIME_COMPARISONS = (
    ROOT / "data/openems_diagnostics/time-window-comparison-t20-to-t30.json",
    ROOT / "data/openems_diagnostics/time-window-comparison-t30-to-t40.json",
    ROOT / "data/openems_diagnostics/time-window-comparison-t40-to-t50.json",
)
MESH_COMPARISONS = (
    ROOT
    / "data/openems_diagnostics/"
    / "mesh-comparison-lambda10-to-lambda12-t40.json",
    ROOT
    / "data/openems_diagnostics/"
    / "mesh-comparison-lambda12-to-lambda14-t40.json",
)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required analysis input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_predictions(path: Path) -> tuple[list[dict[str, str]], dict]:
    if not path.is_file():
        raise FileNotFoundError(f"required analysis input is missing: {path}")
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames or []
    required = {
        "position_norm",
        "frequency_hz",
        "target_vs_re",
        "target_vs_im",
        "target_i_re",
        "target_i_im",
        "pinn_vs_re",
        "pinn_vs_im",
        "pinn_i_re",
        "pinn_i_im",
        "linear_vs_re",
        "linear_vs_im",
        "linear_i_re",
        "linear_i_im",
    }
    missing_columns = sorted(required - set(columns))
    if missing_columns:
        raise ValueError(f"{path} lacks required columns: {missing_columns}")
    if not rows:
        raise ValueError(f"prediction CSV contains no rows: {path}")

    numeric_columns = sorted(required)
    missing_values = {
        column: sum(row[column] in (None, "") for row in rows)
        for column in numeric_columns
    }
    if any(missing_values.values()):
        raise ValueError(f"prediction CSV has missing values: {missing_values}")
    numeric = np.array(
        [[float(row[column]) for column in numeric_columns] for row in rows]
    )
    if not np.all(np.isfinite(numeric)):
        raise ValueError("prediction CSV contains non-finite numeric values")

    keys = [(float(row["frequency_hz"]), float(row["position_norm"])) for row in rows]
    duplicates = len(keys) - len(set(keys))
    if duplicates:
        raise ValueError(f"prediction CSV has {duplicates} duplicate frequency/position rows")

    by_frequency: dict[float, set[float]] = defaultdict(set)
    for frequency_hz, position_norm in keys:
        by_frequency[frequency_hz].add(position_norm)
    node_counts = {len(positions) for positions in by_frequency.values()}
    if len(node_counts) != 1:
        raise ValueError("held-out frequencies have inconsistent profile-node counts")

    quality = {
        "path": str(path.relative_to(ROOT)),
        "rows": len(rows),
        "columns": columns,
        "missing_values_by_numeric_column": missing_values,
        "duplicate_frequency_position_keys": duplicates,
        "frequencies_hz": sorted(by_frequency),
        "profile_nodes_per_frequency": node_counts.pop(),
    }
    return rows, quality


def _complex_relative_l2(
    rows: list[dict[str, str]],
    prediction_re: str,
    prediction_im: str,
    target_re: str,
    target_im: str,
) -> float:
    prediction = np.array(
        [float(row[prediction_re]) + 1j * float(row[prediction_im]) for row in rows]
    )
    target = np.array(
        [float(row[target_re]) + 1j * float(row[target_im]) for row in rows]
    )
    denominator = np.linalg.norm(target)
    if denominator == 0.0 or not np.isfinite(denominator):
        raise ValueError("target profile has a zero or non-finite norm")
    return float(np.linalg.norm(prediction - target) / denominator)


def _openems_frequency_groups(rows: list[dict[str, str]]) -> list[dict]:
    grouped: dict[float, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[float(row["frequency_hz"])].append(row)

    result = []
    for frequency_hz, group in sorted(grouped.items()):
        voltage_pinn = _complex_relative_l2(
            group, "pinn_vs_re", "pinn_vs_im", "target_vs_re", "target_vs_im"
        )
        voltage_interpolation = _complex_relative_l2(
            group,
            "linear_vs_re",
            "linear_vs_im",
            "target_vs_re",
            "target_vs_im",
        )
        current_pinn = _complex_relative_l2(
            group, "pinn_i_re", "pinn_i_im", "target_i_re", "target_i_im"
        )
        current_interpolation = _complex_relative_l2(
            group,
            "linear_i_re",
            "linear_i_im",
            "target_i_re",
            "target_i_im",
        )
        mean_pinn = 0.5 * (voltage_pinn + current_pinn)
        mean_interpolation = 0.5 * (
            voltage_interpolation + current_interpolation
        )
        result.append(
            {
                "frequency_hz": frequency_hz,
                "profile_nodes": len(group),
                "voltage_pinn_relative_l2": voltage_pinn,
                "voltage_interpolation_relative_l2": voltage_interpolation,
                "current_pinn_relative_l2": current_pinn,
                "current_interpolation_relative_l2": current_interpolation,
                "mean_pinn_error": mean_pinn,
                "mean_interpolation_error": mean_interpolation,
                "paired_mean_error_difference": mean_pinn - mean_interpolation,
                "relative_error_increase_percent": (
                    100.0 * (mean_pinn / mean_interpolation - 1.0)
                    if mean_interpolation != 0.0
                    else None
                ),
            }
        )
    return result


def _convergence_rows(paths: tuple[Path, ...], study: str) -> list[dict]:
    rows = []
    for path in paths:
        comparison = _read_json(path)
        for quantity, metric in comparison.get("metrics", {}).items():
            rows.append(
                {
                    "study": study,
                    "comparison": path.stem.replace("time-window-comparison-", "")
                    .replace("mesh-comparison-", ""),
                    "quantity": quantity,
                    "complex_relative_l2": metric["complex_relative_l2"],
                    "threshold": comparison["threshold"],
                    "passes_threshold": metric["passes_threshold"],
                }
            )
    return rows


def _write_group_csv(path: Path, groups: list[dict]) -> None:
    if not groups:
        raise ValueError("no held-out frequency groups were found")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(groups[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(groups)


def _plot_accuracy(reduced: dict, openems: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    methods = ("PINN", "Interpolation")
    colors = {"PINN": "#2878B5", "Interpolation": "#E07A2D"}

    reduced_frequency = reduced["frequency_heldout"]
    openems_test = openems["heldout_test"]
    panels = (
        (
            axes[0],
            "Reduced model: held-out frequencies",
            ("Voltage", "Current"),
            (
                (
                    reduced_frequency["pinn"]["voltage_complex_relative_l2"],
                    reduced_frequency["linear_frequency_interpolation"][
                        "voltage_complex_relative_l2"
                    ],
                ),
                (
                    reduced_frequency["pinn"]["current_complex_relative_l2"],
                    reduced_frequency["linear_frequency_interpolation"][
                        "current_complex_relative_l2"
                    ],
                ),
            ),
        ),
        (
            axes[1],
            "Reduced model: held-out angle",
            ("Voltage", "Current"),
            (
                (reduced["angle_heldout"]["voltage_complex_relative_l2"],),
                (reduced["angle_heldout"]["current_complex_relative_l2"],),
            ),
        ),
        (
            axes[2],
            "OpenEMS: held-out frequencies",
            ("Voltage", "Current"),
            (
                (
                    openems_test["pinn"]["voltage_complex_relative_l2"],
                    openems_test["linear_frequency_interpolation"][
                        "voltage_complex_relative_l2"
                    ],
                ),
                (
                    openems_test["pinn"]["current_complex_relative_l2"],
                    openems_test["linear_frequency_interpolation"][
                        "current_complex_relative_l2"
                    ],
                ),
            ),
        ),
    )
    for axis, title, labels, values in panels:
        x = np.arange(len(labels))
        width = 0.34
        available_methods = [
            method_index
            for method_index in range(len(methods))
            if any(len(pair) > method_index for pair in values)
        ]
        single_method = len(available_methods) == 1
        for method_index, method in enumerate(methods):
            if method_index not in available_methods:
                continue
            heights = [
                pair[method_index] if len(pair) > method_index else np.nan
                for pair in values
            ]
            axis.bar(
                x
                if single_method
                else x + (method_index - 0.5) * width,
                heights,
                0.48 if single_method else width,
                color=colors[method],
                label=method,
            )
        axis.set_title(title)
        axis.set_xticks(x, labels)
        axis.set_ylabel("Complex relative $L_2$ error")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("Recorded held-out accuracy (lower is better)")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_frequency_groups(groups: list[dict], output: Path) -> None:
    if len(groups) != 2:
        raise ValueError(
            "the diagnostic plot expects the two recorded held-out frequencies"
        )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False)
    methods = ("PINN", "Interpolation")
    colors = {"PINN": "#2878B5", "Interpolation": "#E07A2D"}
    for axis, component, title in (
        (axes[0], "voltage", "Scattered voltage"),
        (axes[1], "current", "Normalized current"),
    ):
        x = np.arange(len(groups))
        width = 0.34
        for method_index, method in enumerate(methods):
            key = f"{component}_{method.lower()}_relative_l2"
            axis.bar(
                x + (method_index - 0.5) * width,
                [group[key] for group in groups],
                width,
                color=colors[method],
                label=method,
            )
        axis.set_xticks(
            x,
            [f"{group['frequency_hz'] / 1e6:.0f} MHz" for group in groups],
        )
        axis.set_title(title)
        axis.set_ylabel("Complex relative $L_2$ error")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("OpenEMS diagnostic: error by held-out frequency group")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_convergence(rows: list[dict], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=False)
    colors = {
        "terminal_transfer": "#2878B5",
        "profile_voltage": "#E07A2D",
        "profile_current": "#3A923A",
    }
    labels = {
        "terminal_transfer": "Terminal transfer",
        "profile_voltage": "Profile voltage",
        "profile_current": "Profile current",
    }
    for axis, study, title in (
        (axes[0], "time_window", "Time-window response changes"),
        (axes[1], "mesh", "Mesh response changes"),
    ):
        subset = [row for row in rows if row["study"] == study]
        comparisons = list(dict.fromkeys(row["comparison"] for row in subset))
        x = np.arange(len(comparisons))
        width = 0.24
        for metric_index, quantity in enumerate(colors):
            values = [
                next(
                    row["complex_relative_l2"]
                    for row in subset
                    if row["comparison"] == comparison
                    and row["quantity"] == quantity
                )
                * 100.0
                for comparison in comparisons
            ]
            axis.bar(
                x + (metric_index - 1) * width,
                values,
                width,
                color=colors[quantity],
                label=labels[quantity],
            )
        axis.axhline(5.0, color="black", linestyle="--", linewidth=1, label="5% gate")
        axis.set_xticks(x, comparisons, rotation=25, ha="right")
        axis.set_title(title)
        axis.set_ylabel("Complex relative $L_2$ change (%)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("OpenEMS reference stability checks")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _write_report(
    path: Path,
    quality: dict,
    reduced: dict,
    openems: dict,
    groups: list[dict],
    group_statistics: dict,
    convergence: list[dict],
) -> None:
    group_table = "\n".join(
        "| {frequency:.0f} MHz | {nodes} | {vp:.3f} | {vi:.3f} | "
        "{ip:.3f} | {ii:.3f} | {increase:.1f}% |".format(
            frequency=group["frequency_hz"] / 1e6,
            nodes=group["profile_nodes"],
            vp=group["voltage_pinn_relative_l2"],
            vi=group["voltage_interpolation_relative_l2"],
            ip=group["current_pinn_relative_l2"],
            ii=group["current_interpolation_relative_l2"],
            increase=group["relative_error_increase_percent"],
        )
        for group in groups
    )
    failures = sum(not row["passes_threshold"] for row in convergence)
    report = f"""# Radiated PINN data analysis

## Scope and method

This analysis summarizes existing outputs; it does not retrain either model or
generate new electromagnetic data. Complex relative $L_2$ errors are compared
for the reduced-model PINN and the OpenEMS-supervised diagnostic PINN. OpenEMS
held-out predictions are grouped by frequency before error calculation.
Spatial probes within a profile are treated as correlated observations, not
independent replicates.

## Data-quality checks

- Held-out prediction rows: {quality['rows']}; unique held-out frequencies:
  {len(quality['frequencies_hz'])}; spatial nodes per frequency:
  {quality['profile_nodes_per_frequency']}.
- Missing numeric values: {sum(quality['missing_values_by_numeric_column'].values())};
  duplicate frequency-position keys: {quality['duplicate_frequency_position_keys']}.
- The two held-out groups are {quality['frequencies_hz'][0] / 1e6:.0f} MHz and
  {quality['frequencies_hz'][1] / 1e6:.0f} MHz.

## Accuracy results

For the reduced transmission-line reference, the held-out-frequency mean
profile error is {reduced['frequency_heldout']['pinn']['mean_profile_relative_l2']:.3f}
for the PINN and
{reduced['frequency_heldout']['linear_frequency_interpolation']['mean_profile_relative_l2']:.3f}
for linear interpolation. On the held-out angle case, the PINN mean error is
{reduced['angle_heldout']['mean_profile_relative_l2']:.3f}; no paired baseline
for that case is recorded.

For the OpenEMS diagnostic, aggregate held-out mean profile error is
{openems['heldout_test']['pinn']['mean_profile_relative_l2']:.3f} for the PINN
and {openems['heldout_test']['linear_frequency_interpolation']['mean_profile_relative_l2']:.3f}
for interpolation. The OpenEMS reference is marked
`{openems['reference_status']}`.

| Held-out frequency | Nodes | PINN voltage | Interpolated voltage | PINN current | Interpolated current | Mean-error increase |
|---:|---:|---:|---:|---:|---:|---:|
{group_table}

![Aggregate held-out accuracy](accuracy_comparison.png)

![Errors by frequency group](openems_frequency_group_errors.png)

## Descriptive paired statistics

There are only {group_statistics['independent_frequency_groups']} held-out
frequency groups. Across these groups, the unweighted mean paired difference
in the arithmetic mean of voltage/current relative errors
(`PINN - interpolation`) is
{group_statistics['mean_paired_difference']:.3f}; the sample standard
deviation is {group_statistics['sample_sd_paired_difference']:.3f}.
The paired differences are
{', '.join(f"{difference:.3f}" for difference in group_statistics['paired_differences'])}.
This is descriptive only. No p-value or confidence interval is reported:
with two groups, inferential estimates would be unstable, and spatial nodes
must not be treated as independent samples to inflate the sample size.

## Numerical stability context

{failures} of {len(convergence)} recorded time-window/mesh metric comparisons
fail their stored 5% threshold. In particular, both mesh refinements fail;
these targets are not a converged physical reference.

![Time and mesh response changes](reference_convergence.png)

## Interpretation

Both recorded PINN evaluations are worse than linear interpolation on their
respective held-out-frequency tests. The OpenEMS-supervised result is
diagnostic, not physical validation: its reference is mesh-dependent and
covers only one angle and geometry. These data do not establish statistical
significance, robust generalization, or shielded-cable performance.
"""
    path.write_text(report, encoding="utf-8")


def _write_dashboard(path: Path, summary: dict) -> None:
    groups = summary["openems_frequency_groups"]
    stats = summary["descriptive_group_statistics"]
    openems = summary["openems_metrics"]
    convergence = summary["reference_stability"]
    failed_comparisons = sum(
        not row["passes_threshold"] for row in convergence
    )
    comparison_count = len(convergence)
    test_metrics = openems["heldout_test"]
    pinn_error = test_metrics["pinn"]["mean_profile_relative_l2"]
    interpolation_error = test_metrics["linear_frequency_interpolation"][
        "mean_profile_relative_l2"
    ]
    error_increase = 100.0 * (pinn_error / interpolation_error - 1.0)
    table_rows = "\n".join(
        "<tr>"
        f"<th scope='row'>{group['frequency_hz'] / 1e6:.0f} MHz</th>"
        f"<td>{group['profile_nodes']}</td>"
        f"<td>{group['voltage_pinn_relative_l2']:.3f}</td>"
        f"<td>{group['voltage_interpolation_relative_l2']:.3f}</td>"
        f"<td>{group['current_pinn_relative_l2']:.3f}</td>"
        f"<td>{group['current_interpolation_relative_l2']:.3f}</td>"
        f"<td>{group['relative_error_increase_percent']:.1f}%</td>"
        "</tr>"
        for group in groups
    )
    escaped_status = html.escape(openems["reference_status"])
    dashboard = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Radiated PINN Results Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #172b3a;
      --muted: #526779;
      --line: #d7e0e8;
      --surface: #ffffff;
      --canvas: #f2f6f9;
      --blue: #2878b5;
      --orange: #e07a2d;
      --red: #a63c3c;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: var(--ink); background: var(--canvas); }}
    main {{ max-width: 1440px; margin: auto; padding: 28px; }}
    header {{ display: flex; justify-content: space-between; gap: 24px; align-items: start; }}
    h1 {{ margin: 0 0 8px; font-size: clamp(1.7rem, 3vw, 2.4rem); }}
    h2 {{ margin: 0 0 16px; font-size: 1.2rem; }}
    p {{ color: var(--muted); line-height: 1.55; }}
    .tag {{ padding: 7px 12px; border-radius: 999px; background: #fff0e8; color: #8d4419; font-weight: 700; white-space: nowrap; }}
    .notice {{ margin: 22px 0; padding: 14px 18px; border-left: 4px solid var(--orange); background: #fff; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 18px 0 24px; }}
    .card, section {{ background: var(--surface); border: 1px solid var(--line); border-radius: 12px; }}
    .card {{ padding: 18px; }}
    .label {{ color: var(--muted); font-size: .88rem; }}
    .value {{ margin: 8px 0 4px; font-size: clamp(1.45rem, 2.4vw, 2rem); font-weight: 750; }}
    .detail {{ color: var(--muted); font-size: .84rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    section {{ padding: 20px; margin-bottom: 16px; min-width: 0; }}
    .wide {{ grid-column: 1 / -1; }}
    figure {{ margin: 0; }}
    figure img {{ display: block; width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; }}
    figcaption {{ margin-top: 9px; color: var(--muted); font-size: .88rem; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 11px 12px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }}
    thead th {{ color: var(--muted); font-size: .82rem; }}
    th:first-child, td:first-child {{ text-align: left; }}
    .bad {{ color: var(--red); font-weight: 700; }}
    .links {{ display: flex; flex-wrap: wrap; gap: 12px; }}
    a {{ color: #145e91; }}
    footer {{ color: var(--muted); font-size: .86rem; padding: 8px 0 20px; }}
    @media (max-width: 900px) {{
      main {{ padding: 18px; }}
      .cards {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .grid {{ grid-template-columns: 1fr; }}
      .wide {{ grid-column: auto; }}
    }}
    @media (max-width: 520px) {{
      header {{ display: block; }}
      .tag {{ display: inline-block; margin-top: 10px; }}
      .cards {{ grid-template-columns: 1fr 1fr; gap: 9px; }}
      .card {{ padding: 13px; }}
    }}
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Radiated PINN Results</h1>
      <p>Recorded reduced-model and OpenEMS diagnostic results; no models were retrained for this dashboard.</p>
    </div>
    <span class="tag">Diagnostic — not physically validated</span>
  </header>
  <div class="notice">
    OpenEMS reference status: <strong>{escaped_status}</strong>. The current held-out analysis has
    {stats['independent_frequency_groups']} frequency groups, so group-level statistics are descriptive only.
  </div>
  <div class="cards">
    <article class="card">
      <div class="label">OpenEMS held-out mean error · PINN</div>
      <div class="value">{pinn_error:.3f}</div>
      <div class="detail">Complex relative profile L<sub>2</sub> error</div>
    </article>
    <article class="card">
      <div class="label">Linear interpolation baseline</div>
      <div class="value">{interpolation_error:.3f}</div>
      <div class="detail">Same held-out frequencies</div>
    </article>
    <article class="card">
      <div class="label">PINN error vs baseline</div>
      <div class="value bad">+{error_increase:.1f}%</div>
      <div class="detail">Higher aggregate mean profile error</div>
    </article>
    <article class="card">
      <div class="label">Reference checks over 5% gate</div>
      <div class="value bad">{failed_comparisons}/{comparison_count}</div>
      <div class="detail">Time-window and mesh metric comparisons</div>
    </article>
  </div>
  <div class="grid">
    <section class="wide">
      <h2>OpenEMS held-out frequency groups</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>Frequency</th><th>Nodes</th><th>PINN V</th><th>Interp. V</th>
            <th>PINN I</th><th>Interp. I</th><th>Mean-error increase</th>
          </tr></thead>
          <tbody>{table_rows}</tbody>
        </table>
      </div>
      <p>Across frequency groups, mean paired difference (PINN − interpolation):
        <strong>{stats['mean_paired_difference']:.3f}</strong>
        (sample SD {stats['sample_sd_paired_difference']:.3f}; n =
        {stats['independent_frequency_groups']}). No p-value or confidence interval is reported.</p>
    </section>
    <section>
      <h2>Held-out model comparisons</h2>
      <figure><img src="accuracy_comparison.png" alt="Held-out errors for reduced-model and OpenEMS PINNs, with interpolation baselines where available">
        <figcaption>Complex relative L<sub>2</sub> errors; lower is better. The held-out-angle panel has no paired interpolation baseline.</figcaption></figure>
    </section>
    <section>
      <h2>Error by frequency</h2>
      <figure><img src="openems_frequency_group_errors.png" alt="OpenEMS diagnostic error by held-out frequency for voltage and current">
        <figcaption>Complex relative L<sub>2</sub> error is shown separately for voltage and normalized current.</figcaption></figure>
    </section>
    <section class="wide">
      <h2>Reference stability checks</h2>
      <figure><img src="reference_convergence.png" alt="Time-window and mesh response changes against the five percent stability threshold">
        <figcaption>Dashed line marks the 5% threshold. Both mesh refinements exceed it, so the OpenEMS target is not convergence-certified.</figcaption></figure>
    </section>
    <section class="wide">
      <h2>Interpretation and limitations</h2>
      <ul>
        <li>The reduced-model PINN and OpenEMS-supervised PINN both have higher held-out-frequency error than linear interpolation.</li>
        <li>Two independent frequency groups do not support reliable inferential claims; nine spatial nodes per frequency are not independent replicates.</li>
        <li>The OpenEMS-trained model is diagnostic for one geometry and angle. The reference is mesh-dependent; shielded-cable performance is not assessed.</li>
      </ul>
      <div class="links">
        <a href="analysis_report.md">Full analysis report</a>
        <a href="analysis_summary.json">Machine-readable summary</a>
        <a href="openems_frequency_group_errors.csv">Frequency-group CSV</a>
      </div>
    </section>
  </div>
  <footer>Generated from the repository’s recorded analysis artifacts. This dashboard does not imply physical validation.</footer>
</main>
</body>
</html>
"""
    path.write_text(dashboard, encoding="utf-8")


def analyze(output_dir: Path) -> dict:
    reduced = _read_json(REDUCED_METRICS)
    openems = _read_json(OPENEMS_METRICS)
    predictions, quality = _read_predictions(OPENEMS_PREDICTIONS)
    groups = _openems_frequency_groups(predictions)
    if len(groups) < 2:
        raise ValueError("at least two independent frequency groups are required")

    paired_differences = [
        group["paired_mean_error_difference"] for group in groups
    ]
    group_statistics = {
        "independent_frequency_groups": len(groups),
        "paired_differences": paired_differences,
        "mean_paired_difference": float(np.mean(paired_differences)),
        "median_paired_difference": float(np.median(paired_differences)),
        "sample_sd_paired_difference": float(
            np.std(paired_differences, ddof=1)
        )
        if len(paired_differences) > 1
        else None,
        "inferential_test_performed": False,
        "reason": (
            "Only two held-out frequency groups are available; spatial "
            "profile nodes are correlated and are not independent replicates."
        ),
    }
    convergence = _convergence_rows(TIME_COMPARISONS, "time_window")
    convergence += _convergence_rows(MESH_COMPARISONS, "mesh")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_group_csv(output_dir / "openems_frequency_group_errors.csv", groups)
    _plot_accuracy(reduced, openems, output_dir / "accuracy_comparison.png")
    _plot_frequency_groups(groups, output_dir / "openems_frequency_group_errors.png")
    _plot_convergence(convergence, output_dir / "reference_convergence.png")
    summary = {
        "inputs": {
            "reduced_model_metrics": str(REDUCED_METRICS.relative_to(ROOT)),
            "openems_metrics": str(OPENEMS_METRICS.relative_to(ROOT)),
            "openems_predictions": quality["path"],
            "time_comparison_files": [
                str(path.relative_to(ROOT)) for path in TIME_COMPARISONS
            ],
            "mesh_comparison_files": [
                str(path.relative_to(ROOT)) for path in MESH_COMPARISONS
            ],
        },
        "data_quality": quality,
        "reduced_model_metrics": reduced,
        "openems_metrics": openems,
        "openems_frequency_groups": groups,
        "descriptive_group_statistics": group_statistics,
        "reference_stability": convergence,
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_dashboard(output_dir / "dashboard.html", summary)
    _write_report(
        output_dir / "analysis_report.md",
        quality,
        reduced,
        openems,
        groups,
        group_statistics,
        convergence,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_pinn_data_analysis"),
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    summary = analyze(output_dir)
    print(json.dumps({
        "output_dir": str(output_dir),
        "frequency_groups": summary["data_quality"]["frequencies_hz"],
        "mean_paired_error_difference": summary[
            "descriptive_group_statistics"
        ]["mean_paired_difference"],
        "inferential_test_performed": summary[
            "descriptive_group_statistics"
        ]["inferential_test_performed"],
    }, indent=2))


if __name__ == "__main__":
    main()
