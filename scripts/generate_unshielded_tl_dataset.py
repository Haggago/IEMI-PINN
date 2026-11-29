#!/usr/bin/env python3
"""Generate a paper-style angle ensemble for the derived unshielded TL model."""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from iemi_pinn.field_to_line import (
    C0,
    MU0,
    WireOverGround,
    solve_profile_ivp,
    transfer_spectrum,
)


Z0_OHM = MU0 * C0
ENERGY_DENSITY_J_M2 = 1.0e-3
F_MIN_HZ = 300.0e6
F_MAX_HZ = 1.5e9


def _draw_angles(count: int, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.0, 90.0, count),
        rng.uniform(0.0, 360.0, count),
        rng.uniform(0.0, 360.0, count),
    )


def _worst_case_voltage(
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    eta_deg: np.ndarray,
    frequencies_hz: np.ndarray,
    model: WireOverGround,
    batch_size: int,
) -> np.ndarray:
    peak_voltage = np.empty(len(theta_deg), dtype=np.float64)
    theta_rad = np.deg2rad(theta_deg)
    phi_rad = np.deg2rad(phi_deg)
    eta_rad = np.deg2rad(eta_deg)
    for start in range(0, len(theta_deg), batch_size):
        stop = min(start + batch_size, len(theta_deg))
        transfer = transfer_spectrum(
            frequencies_hz,
            theta_rad[start:stop],
            phi_rad[start:stop],
            eta_rad[start:stop],
            model,
        )
        band_integral = np.trapezoid(
            np.abs(transfer) ** 2, frequencies_hz, axis=1
        )
        peak_voltage[start:stop] = np.sqrt(
            2.0 * Z0_OHM * ENERGY_DENSITY_J_M2 * band_integral
        )
    return peak_voltage


def _grid_convergence(
    angles: tuple[np.ndarray, np.ndarray, np.ndarray],
    model: WireOverGround,
) -> dict:
    theta, phi, eta = angles
    responses = {}
    for count in (41, 81, 161):
        frequencies = np.linspace(F_MIN_HZ, F_MAX_HZ, count)
        responses[count] = _worst_case_voltage(
            theta,
            phi,
            eta,
            frequencies,
            model,
            batch_size=128,
        )
    reference = responses[161]
    return {
        str(count): {
            "samples": len(theta),
            "peak_voltage_relative_l2_to_161": float(
                np.linalg.norm(values - reference)
                / np.linalg.norm(reference)
            ),
            "maximum_relative_difference_to_161": float(
                np.max(
                    np.abs(values - reference)
                    / np.maximum(np.abs(reference), np.finfo(float).eps)
                )
            ),
        }
        for count, values in responses.items()
    }


def _plot_results(
    output_dir: Path,
    frequencies: np.ndarray,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    eta_deg: np.ndarray,
    peak_voltage: np.ndarray,
    model: WireOverGround,
) -> None:
    order = np.argsort(peak_voltage)
    selected = {
        "median": order[len(order) // 2],
        "95th percentile": order[min(int(0.95 * len(order)), len(order) - 1)],
        "maximum in sample": order[-1],
    }
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sorted_voltage = peak_voltage[order]
    cdf = (np.arange(len(order)) + 1) / len(order)
    axes[0].plot(sorted_voltage, cdf, color="#1f77b4", linewidth=2)
    axes[0].set_xlabel("Energy-constrained peak load voltage (V)")
    axes[0].set_ylabel("Empirical CDF")
    axes[0].grid(True, alpha=0.3)
    scatter = axes[1].scatter(
        theta_deg[:: max(1, len(theta_deg) // 8000)],
        peak_voltage[:: max(1, len(peak_voltage) // 8000)],
        c=eta_deg[:: max(1, len(eta_deg) // 8000)],
        s=8,
        alpha=0.55,
        cmap="twilight",
    )
    axes[1].set_xlabel(r"Incidence $\theta$ (degrees)")
    axes[1].set_ylabel("Energy-constrained peak load voltage (V)")
    figure.colorbar(scatter, ax=axes[1], label=r"Polarization $\eta$ (degrees)")
    figure.suptitle("Unshielded wire-over-ground: angle-ensemble response")
    figure.tight_layout()
    figure.savefig(output_dir / "unshielded_angle_cdf.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    for label, sample_index in selected.items():
        transfer = transfer_spectrum(
            frequencies,
            [np.deg2rad(theta_deg[sample_index])],
            [np.deg2rad(phi_deg[sample_index])],
            [np.deg2rad(eta_deg[sample_index])],
            model,
        )[0]
        axis.plot(
            frequencies / 1e9,
            np.abs(transfer),
            label=(
                f"{label}: theta={theta_deg[sample_index]:.1f}, "
                f"phi={phi_deg[sample_index]:.1f}, "
                f"eta={eta_deg[sample_index]:.1f} deg"
            ),
        )
    axis.set_xlabel("Frequency (GHz)")
    axis.set_ylabel(r"$|V_L/E_0|$ (m)")
    axis.set_title("Field-to-load transfer spectra")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "unshielded_transfer_spectra.png", dpi=180)
    plt.close(figure)

    profile_positions = np.linspace(0.0, model.length_m, 101)
    voltage, current = solve_profile_ivp(
        900e6,
        np.deg2rad(30.0),
        0.0,
        np.deg2rad(45.0),
        profile_positions,
        model,
    )
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(profile_positions, np.abs(voltage), color="#1f77b4")
    axes[1].plot(profile_positions, np.abs(current), color="#d62728")
    axes[0].set_ylabel(r"$|V/E_0|$ (m)")
    axes[1].set_ylabel(r"$|I/E_0|$ (A m/V)")
    axes[1].set_xlabel("Position along wire (m)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.suptitle(
        "Reduced TL profile per unit incident field "
        "(900 MHz, theta=30°, phi=0°, eta=45°)"
    )
    figure.tight_layout()
    figure.savefig(output_dir / "unshielded_nominal_profile.png", dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> dict:
    if args.samples < 100:
        raise ValueError("samples must be at least 100")
    if args.frequency_points < 3:
        raise ValueError("frequency_points must be at least 3")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model = WireOverGround(
        length_m=args.length_m,
        height_m=args.height_m,
        radius_m=args.wire_radius_m,
        left_load_ohm=args.zl_ohm,
        right_load_ohm=args.zr_ohm,
        loss_model=args.loss_model,
    )
    theta_deg, phi_deg, eta_deg = _draw_angles(args.samples, args.seed)
    frequencies = np.linspace(F_MIN_HZ, F_MAX_HZ, args.frequency_points)
    start_time = time.perf_counter()
    peak_voltage = _worst_case_voltage(
        theta_deg,
        phi_deg,
        eta_deg,
        frequencies,
        model,
        args.batch_size,
    )
    elapsed_s = time.perf_counter() - start_time

    quantiles = {
        str(q): float(np.quantile(peak_voltage, q))
        for q in (0.5, 0.9, 0.95, 0.99, 0.999)
    }
    dataset_path = output_dir / "unshielded_angle_ensemble.csv"
    with dataset_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "sample_id",
                "theta_deg",
                "phi_deg",
                "eta_deg",
                "worst_case_peak_voltage_v",
            ]
        )
        writer.writerows(
            zip(
                np.arange(args.samples),
                theta_deg,
                phi_deg,
                eta_deg,
                peak_voltage,
            )
        )

    convergence_angles = _draw_angles(256, args.seed + 1)
    grid_convergence = _grid_convergence(convergence_angles, model)
    metrics = {
        "model": "Agrawal scattered-voltage TL above infinite PEC ground",
        "scope": (
            "Unshielded wire only; reduced-order quasi-TEM model. This is not "
            "a reproduction of the paper's FIT/MoM coupling length."
        ),
        "loss_model": args.loss_model,
        "samples": args.samples,
        "seed": args.seed,
        "angle_distributions": {
            "theta_deg": "Uniform[0, 90]",
            "phi_deg": "Uniform[0, 360]",
            "eta_deg": "Uniform[0, 360]",
            "independent": True,
            "cable_orientation_deg": 0.0,
        },
        "geometry": {
            "length_m": args.length_m,
            "height_m": args.height_m,
            "wire_radius_m": args.wire_radius_m,
            "left_load_ohm": args.zl_ohm,
            "right_load_ohm": args.zr_ohm,
            "ground": "infinite PEC",
        },
        "excitation": {
            "band_hz": [F_MIN_HZ, F_MAX_HZ],
            "energy_density_j_m2": ENERGY_DENSITY_J_M2,
            "waveform": "energy-optimal band-limited pulse for each angle",
            "fourier_convention": (
                "Bilateral e^(+jwt) transform; W=(1/Z0) integral |E(t)|^2 dt; "
                "Vpeak=sqrt(2 Z0 W integral_f |H(f)|^2 df)."
            ),
        },
        "frequency_points": args.frequency_points,
        "frequency_grid_convergence": grid_convergence,
        "response_statistics_v": {
            "mean": float(np.mean(peak_voltage)),
            "std": float(np.std(peak_voltage, ddof=1)),
            "median": quantiles["0.5"],
            "quantiles": quantiles,
            "maximum_sampled": float(np.max(peak_voltage)),
            "minimum": float(np.min(peak_voltage)),
        },
        "runtime_seconds": elapsed_s,
        "files": {
            "dataset": dataset_path.name,
            "cdf_figure": "unshielded_angle_cdf.png",
            "transfer_figure": "unshielded_transfer_spectra.png",
            "profile_figure": "unshielded_nominal_profile.png",
        },
        "limitations": [
            "Infinite PEC ground and quasi-TEM wire parameters.",
            "No radiation loss, finite-ground edge effects, or full-wave antenna pattern.",
            "Copper-loss option is a declared scenario assumption, not the paper's lossless-wire baseline.",
            "Shielded cable, braid transfer impedance, and external shield currents are not modeled.",
            "Monte Carlo samples are conditional on this reduced model and its uniform angle distributions.",
        ],
    }
    _plot_results(
        output_dir,
        frequencies,
        theta_deg,
        phi_deg,
        eta_deg,
        peak_voltage,
        model,
    )
    metrics_path = output_dir / "unshielded_angle_ensemble_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--frequency-points", type=int, default=161)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--length-m", type=float, default=1.0)
    parser.add_argument("--height-m", type=float, default=0.01)
    parser.add_argument("--wire-radius-m", type=float, default=0.001)
    parser.add_argument("--zl-ohm", type=float, default=50.0)
    parser.add_argument("--zr-ohm", type=float, default=50.0)
    parser.add_argument("--loss-model", choices=("lossless", "copper"), default="copper")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_iemi"),
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
