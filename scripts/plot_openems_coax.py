#!/usr/bin/env python3
"""Plot OpenEMS coax geometry and simulated response data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle


def _load_results(csv_path):
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"No response rows found in {csv_path}")
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def _complex(data, prefix):
    return data[f"{prefix}_real"] + 1j * data[f"{prefix}_imag"]


def plot_geometry(metadata, output_dir):
    inner = metadata["inner_radius_m"] * 1e3
    dielectric = metadata["dielectric_radius_m"] * 1e3
    outer = metadata["outer_conductor_outer_radius_m"] * 1e3
    length = metadata["length_m"] * 1e3
    offset = metadata["measurement_plane_offset_m"] * 1e3

    fig, (cross, side) = plt.subplots(1, 2, figsize=(12, 5))
    cross.add_patch(Circle((0, 0), outer, color="#555555", label="PEC outer conductor"))
    cross.add_patch(
        Circle(
            (0, 0),
            dielectric,
            color="#73b7d8",
            label=f"PTFE, εr={metadata['epsilon_r']:g}",
        )
    )
    cross.add_patch(Circle((0, 0), inner, color="#c46d32", label="PEC inner conductor"))
    cross.set(
        xlim=(-outer * 1.15, outer * 1.15),
        ylim=(-outer * 1.15, outer * 1.15),
        xlabel="x (mm)",
        ylabel="y (mm)",
        title="Coax cross-section",
        aspect="equal",
    )
    cross.grid(alpha=0.2)
    cross.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1, frameon=False)
    cross.annotate(
        f"a = {inner:g} mm\nb = {dielectric:g} mm\nZ₀ = "
        f"{metadata['analytic_characteristic_impedance_ohm']:.2f} Ω",
        xy=(0.04, 0.96),
        xycoords="axes fraction",
        va="top",
        bbox={"boxstyle": "round", "fc": "white", "alpha": 0.9},
    )

    side.set_title("Longitudinal model and port reference planes")
    side.add_patch(Rectangle((0, -outer), length, 2 * outer, color="#555555"))
    side.add_patch(Rectangle((0, -dielectric), length, 2 * dielectric, color="#73b7d8"))
    side.add_patch(Rectangle((0, -inner), length, 2 * inner, color="#c46d32"))
    side.axvline(offset, color="#1f77b4", linestyle="--", label="Port 1 reference plane")
    side.axvline(length - offset, color="#d62728", linestyle="--", label="Port 2 reference plane")
    side.set(
        xlim=(0, length),
        ylim=(-outer * 1.2, outer * 1.2),
        xlabel="z (mm)",
        ylabel="radial extent (mm)",
    )
    side.set_yticks([-outer, -dielectric, -inner, 0, inner, dielectric, outer])
    side.grid(alpha=0.2)
    side.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False)
    fig.suptitle(
        "OpenEMS PTFE coaxial cable setup "
        f"(analytic Z₀ = {metadata['analytic_characteristic_impedance_ohm']:.2f} Ω)"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "coax_geometry.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_s_parameters(data, output_dir):
    frequency_ghz = data["frequency_hz"] / 1e9
    s11 = _complex(data, "s11")
    s21 = _complex(data, "s21")
    s11_db = 20 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20 * np.log10(np.maximum(np.abs(s21), 1e-15))
    phase_deg = data["s21_phase_deg"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(frequency_ghz, s11_db, "o-", label="$S_{11}$")
    axes[0].plot(frequency_ghz, s21_db, "s-", label="$S_{21}$")
    axes[0].axhline(-10, color="gray", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_title("OpenEMS coaxial S-parameters")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(frequency_ghz, phase_deg, "o-", label="OpenEMS $S_{21}$")
    axes[1].set_xlabel("Frequency (GHz)")
    axes[1].set_ylabel("Unwrapped phase (degrees)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "coax_s_parameters.png", dpi=180)
    plt.close(fig)


def plot_impedance(data, metadata, output_dir):
    frequency_ghz = data["frequency_hz"] / 1e9
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(frequency_ghz, data["zref_real_ohm"], "o-", label="OpenEMS")
    axes[0].axhline(
        metadata["analytic_characteristic_impedance_ohm"],
        color="black",
        linestyle="--",
        label="Analytic TEM $Z_0$",
    )
    axes[0].set_ylabel("Real impedance (Ω)")
    axes[0].legend()
    axes[1].plot(frequency_ghz, data["zref_imag_ohm"], "o-", color="#d62728")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xlabel("Frequency (GHz)")
    axes[1].set_ylabel("Imaginary impedance (Ω)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.suptitle("Coaxial characteristic impedance")
    fig.tight_layout()
    fig.savefig(output_dir / "coax_impedance.png", dpi=180)
    plt.close(fig)


def plot_tem_field(data, metadata, output_dir):
    frequency = data["frequency_hz"]
    target_frequency = 0.5 * (metadata["frequency_min_hz"] + metadata["frequency_max_hz"])
    index = int(np.argmin(np.abs(frequency - target_frequency)))
    voltage_ratio = abs(_complex(data, "voltage_over_incident")[index])
    inner = metadata["inner_radius_m"]
    dielectric = metadata["dielectric_radius_m"]
    outer = metadata["outer_conductor_outer_radius_m"]

    coordinates = np.linspace(-outer, outer, 401)
    x, y = np.meshgrid(coordinates, coordinates)
    radius = np.hypot(x, y)
    valid = (radius >= inner) & (radius <= dielectric)
    field_over_incident = np.full_like(radius, np.nan, dtype=float)
    field_over_incident[valid] = voltage_ratio / (
        radius[valid] * np.log(dielectric / inner)
    )

    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(
        field_over_incident,
        origin="lower",
        extent=(-outer * 1e3, outer * 1e3, -outer * 1e3, outer * 1e3),
        cmap="magma",
    )
    axis.add_patch(Circle((0, 0), inner * 1e3, fill=False, color="white", linewidth=1))
    axis.add_patch(
        Circle((0, 0), dielectric * 1e3, fill=False, color="white", linewidth=1)
    )
    axis.add_patch(Circle((0, 0), outer * 1e3, fill=False, color="white", linewidth=1))
    axis.set(
        xlabel="x (mm)",
        ylabel="y (mm)",
        title=(
            "TEM radial E-field reconstruction at "
            f"{frequency[index] / 1e9:.2f} GHz"
        ),
        aspect="equal",
    )
    fig.colorbar(image, ax=axis, label=r"$|E_r|/|V_{inc}|$ (m$^{-1}$)")
    fig.text(
        0.5,
        0.02,
        "Derived from simulated port voltage and the ideal coax TEM field profile; not a full-volume field dump.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_dir / "coax_tem_field.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/openems_coax_response.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/openems_coax"))
    args = parser.parse_args()

    metadata_path = args.input.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    data = _load_results(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_geometry(metadata, args.output_dir)
    plot_s_parameters(data, args.output_dir)
    plot_impedance(data, metadata, args.output_dir)
    plot_tem_field(data, metadata, args.output_dir)
    print(f"Figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
