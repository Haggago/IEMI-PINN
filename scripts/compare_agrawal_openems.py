#!/usr/bin/env python3
"""Compare the reduced Agrawal TL response with an OpenEMS wire case."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from iemi_pinn.field_to_line import (
    WireOverGround,
    plane_wave_electric_field,
    transfer_spectrum,
)


def _read_left_port(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["port"] == "left":
                rows.append(row)
    if not rows:
        raise ValueError(f"No left-port rows in {path}")
    rows.sort(key=lambda row: float(row["frequency_hz"]))
    frequencies = np.array(
        [float(row["frequency_hz"]) for row in rows], dtype=np.float64
    )
    transfer = np.array(
        [
            float(row["transfer_re_m"]) + 1j * float(row["transfer_im_m"])
            for row in rows
        ],
        dtype=np.complex128,
    )
    return frequencies, transfer


def _complex_relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    denominator = np.linalg.norm(reference)
    if not np.isfinite(denominator) or denominator == 0.0:
        raise ValueError("reference response must have a finite nonzero norm")
    return float(np.linalg.norm(prediction - reference) / denominator)


def _peak_magnitude_relative_error(
    prediction: np.ndarray, reference: np.ndarray
) -> float:
    reference_peak = float(np.max(np.abs(reference)))
    if not np.isfinite(reference_peak) or reference_peak == 0.0:
        raise ValueError("reference peak magnitude must be finite and nonzero")
    prediction_peak = float(np.max(np.abs(prediction)))
    return abs(prediction_peak - reference_peak) / reference_peak


def compare(args: argparse.Namespace) -> dict:
    frequencies, measured_transfer = _read_left_port(args.input)
    theta = np.deg2rad(args.theta_deg)
    phi = np.deg2rad(args.phi_deg)
    eta = np.pi / 2.0
    model = WireOverGround(
        length_m=args.length_m,
        height_m=args.height_m,
        radius_m=args.wire_radius_m,
        left_load_ohm=args.zl_ohm,
        right_load_ohm=args.zr_ohm,
        loss_model="lossless",
    )
    p_polarization = np.array(
        [
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
            np.sin(theta),
        ]
    )
    reference_field_factor = np.array(
        [
            np.dot(
                plane_wave_electric_field(
                    frequency,
                    [[0.0, 0.0, args.height_m]],
                    theta,
                    phi,
                    eta,
                )[0],
                p_polarization,
            )
            for frequency in frequencies
        ]
    )
    openems_per_incident = measured_transfer * reference_field_factor

    responses = {}
    metrics = {}
    for loss_model in ("lossless", "copper"):
        candidate = WireOverGround(
            length_m=args.length_m,
            height_m=args.height_m,
            radius_m=args.wire_radius_m,
            left_load_ohm=args.zl_ohm,
            right_load_ohm=args.zr_ohm,
            loss_model=loss_model,
        )
        prediction = transfer_spectrum(
            frequencies, [theta], [phi], [eta], candidate
        )[0]
        responses[loss_model] = prediction
        metrics[loss_model] = {
            "complex_relative_l2": _complex_relative_l2(
                prediction, openems_per_incident
            ),
            "magnitude_relative_l2": _complex_relative_l2(
                np.abs(prediction), np.abs(openems_per_incident)
            ),
            "peak_magnitude_relative_error": _peak_magnitude_relative_error(
                prediction, openems_per_incident
            ),
            "phase_rmse_deg": float(
                np.sqrt(
                    np.mean(
                        np.angle(
                            prediction * np.conj(openems_per_incident),
                            deg=True,
                        )
                        ** 2
                    )
                )
            ),
        }

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(
        frequencies / 1e9,
        np.abs(openems_per_incident),
        "o",
        label="OpenEMS (normalized to incident amplitude)",
    )
    axes[1].plot(
        frequencies / 1e9,
        np.angle(openems_per_incident, deg=True),
        "o",
        label="OpenEMS",
    )
    for loss_model, prediction in responses.items():
        axes[0].plot(
            frequencies / 1e9,
            np.abs(prediction),
            label=f"Agrawal TL ({loss_model})",
        )
        axes[1].plot(
            frequencies / 1e9,
            np.angle(prediction, deg=True),
            label=f"Agrawal TL ({loss_model})",
        )
    axes[0].set_ylabel(r"$|V_L/E_0|$ (m)")
    axes[1].set_ylabel("Phase (degrees)")
    axes[1].set_xlabel("Frequency (GHz)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle(
        f"Unshielded wire: OpenEMS vs reduced TL, "
        f"$\\theta={args.theta_deg:g}^\\circ$, "
        f"$\\phi={args.phi_deg:g}^\\circ$, p-polarized"
    )
    figure.tight_layout()
    figure.savefig(output_dir / "openems_agrawal_comparison.png", dpi=180)
    plt.close(figure)

    result = {
        "scope": (
            "Single p-polarized unshielded wire case; OpenEMS transfer "
            "renormalized from its local reference-field projection to the "
            "incident amplitude at the ground-plane origin."
        ),
        "openems_csv": str(args.input),
        "theta_deg": args.theta_deg,
        "phi_deg": args.phi_deg,
        "polarization": "p",
        "frequencies_hz": frequencies.tolist(),
        "metrics": metrics,
        "acceptance": {
            "convergence_certified": False,
            "single_setup_accuracy_thresholds_met": all(
                values["complex_relative_l2"] <= 0.10
                and values["peak_magnitude_relative_error"] <= 0.10
                for values in metrics.values()
            ),
            "model_validated": False,
            "reason": (
                "A single OpenEMS mesh/time setup is a comparison, not a "
                "convergence study."
            ),
        },
        "figure": "openems_agrawal_comparison.png",
    }
    (output_dir / "openems_agrawal_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/radiated_iemi"),
    )
    parser.add_argument("--theta-deg", type=float, default=45.0)
    parser.add_argument("--phi-deg", type=float, default=0.0)
    parser.add_argument("--length-m", type=float, default=1.0)
    parser.add_argument("--height-m", type=float, default=0.01)
    parser.add_argument("--wire-radius-m", type=float, default=0.001)
    parser.add_argument("--zl-ohm", type=float, default=50.0)
    parser.add_argument("--zr-ohm", type=float, default=50.0)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
