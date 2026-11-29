#!/usr/bin/env python3
"""Simulate a PTFE-filled coaxial line and save its S-parameter response."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _mesh_lines(low, high, max_step, feature_lines=()):
    regular = np.arange(low, high + max_step * 0.5, max_step)
    return np.unique(np.concatenate(([low, high], regular, feature_lines)))


def characteristic_impedance(epsilon_r, inner_radius_m, dielectric_radius_m):
    """Return the TEM impedance of an ideal coaxial line in ohms."""
    return 60 / np.sqrt(epsilon_r) * np.log(dielectric_radius_m / inner_radius_m)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length-m", type=float, default=1.0)
    parser.add_argument("--epsilon-r", type=float, default=2.1)
    parser.add_argument("--inner-radius-mm", type=float, default=1.0)
    parser.add_argument("--dielectric-radius-mm", type=float, default=3.345)
    parser.add_argument("--outer-radius-mm", type=float, default=3.8)
    parser.add_argument("--f-min-ghz", type=float, default=0.3)
    parser.add_argument("--f-max-ghz", type=float, default=1.5)
    parser.add_argument("--frequency-points", type=int, default=17)
    parser.add_argument("--mesh-transverse-mm", type=float, default=0.25)
    parser.add_argument("--mesh-axial-mm", type=float, default=5.0)
    parser.add_argument("--max-time-ns", type=float, default=25.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/openems_coax_response.csv"),
    )
    args = parser.parse_args()

    if args.length_m <= 0 or args.epsilon_r <= 1:
        parser.error("--length-m must be positive and --epsilon-r must exceed 1")
    if not (0 < args.inner_radius_mm < args.dielectric_radius_mm < args.outer_radius_mm):
        parser.error("radii must satisfy 0 < inner < dielectric < outer")
    if not (0 < args.f_min_ghz < args.f_max_ghz):
        parser.error("frequency limits must satisfy 0 < f-min < f-max")
    if args.frequency_points < 2:
        parser.error("--frequency-points must be at least 2")
    if args.mesh_transverse_mm <= 0 or args.mesh_axial_mm <= 0 or args.max_time_ns <= 0:
        parser.error("mesh spacings and --max-time-ns must be positive")
    return args


def generate(args):
    try:
        from CSXCAD import ContinuousStructure
        from openEMS import __version__ as openems_version
        from openEMS import openEMS
        from openEMS.ports import CoaxialPort
    except ImportError as exc:
        raise RuntimeError(
            "OpenEMS Python bindings are missing. Run this script with the "
            "Python environment that has OpenEMS installed."
        ) from exc

    unit = 1e-3
    length_mm = args.length_m * 1e3
    inner_mm = args.inner_radius_mm
    dielectric_mm = args.dielectric_radius_mm
    outer_mm = args.outer_radius_mm
    transverse_mm = args.mesh_transverse_mm
    axial_mm = args.mesh_axial_mm
    feed_shift_mm = min(10 * axial_mm, length_mm / 8)
    measurement_shift_mm = length_mm / 4
    frequencies = np.linspace(args.f_min_ghz, args.f_max_ghz, args.frequency_points) * 1e9
    f_center = (args.f_min_ghz + args.f_max_ghz) * 0.5e9
    f_cutoff = (args.f_max_ghz - args.f_min_ghz) * 0.5e9

    fdtd = openEMS(EndCriteria=0, MaxTime=args.max_time_ns * 1e-9)
    fdtd.SetGaussExcite(f_center, f_cutoff)
    fdtd.SetBoundaryCond(["PEC", "PEC", "PEC", "PEC", "PML_8", "PML_8"])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(unit)

    extent_mm = outer_mm + 2 * transverse_mm
    cross_section_features = np.array(
        [-outer_mm, -dielectric_mm, -inner_mm, 0, inner_mm, dielectric_mm, outer_mm]
    )
    xy_lines = _mesh_lines(
        -extent_mm, extent_mm, transverse_mm, cross_section_features
    )
    z_lines = _mesh_lines(
        0,
        length_mm,
        axial_mm,
        [feed_shift_mm, length_mm / 2, length_mm - feed_shift_mm],
    )
    mesh.AddLine("x", xy_lines)
    mesh.AddLine("y", xy_lines)
    mesh.AddLine("z", z_lines)

    metal = csx.AddMetal("PEC")
    ptfe = csx.AddMaterial("PTFE", epsilon=args.epsilon_r)
    half_length = length_mm / 2
    first_port = CoaxialPort(
        csx,
        1,
        metal,
        ptfe,
        [0, 0, 0],
        [0, 0, half_length],
        "z",
        inner_mm,
        dielectric_mm,
        outer_mm,
        excite=1,
        FeedShift=feed_shift_mm,
        MeasPlaneShift=measurement_shift_mm,
        priority=10,
    )
    second_port = CoaxialPort(
        csx,
        2,
        metal,
        ptfe,
        [0, 0, length_mm],
        [0, 0, half_length],
        "z",
        inner_mm,
        dielectric_mm,
        outer_mm,
        MeasPlaneShift=measurement_shift_mm,
        priority=10,
    )

    previous_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="iemi-openems-coax-") as temp_dir:
        sim_path = Path(temp_dir) / "simulation"
        try:
            fdtd.Run(str(sim_path), cleanup=True, exact_endcriteria=True)
        finally:
            os.chdir(previous_cwd)

        first_port.CalcPort(str(sim_path), frequencies)
        second_port.CalcPort(str(sim_path), frequencies)
        z_ref = np.asarray(first_port.Z_ref).copy()
        first_port.CalcPort(str(sim_path), frequencies, ref_impedance=50.0)
        second_port.CalcPort(str(sim_path), frequencies, ref_impedance=50.0)

    s11 = first_port.uf_ref / first_port.uf_inc
    s21 = second_port.uf_ref / first_port.uf_inc
    voltage_over_incident = first_port.uf_tot / first_port.uf_inc
    z0_analytic = characteristic_impedance(
        args.epsilon_r, inner_mm * unit, dielectric_mm * unit
    )
    phase_length_m = (length_mm - 2 * measurement_shift_mm) * unit
    s21_phase_deg = np.rad2deg(np.unwrap(np.angle(s21)))

    arrays = (s11, s21, voltage_over_incident, z_ref)
    if not all(np.all(np.isfinite(values)) for values in arrays):
        raise RuntimeError("OpenEMS returned non-finite coax response values")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(
            [
                "frequency_hz",
                "s11_real",
                "s11_imag",
                "s11_db",
                "s21_real",
                "s21_imag",
                "s21_db",
                "s21_phase_deg",
                "zref_real_ohm",
                "zref_imag_ohm",
                "voltage_over_incident_real",
                "voltage_over_incident_imag",
            ]
        )
        for index, frequency in enumerate(frequencies):
            writer.writerow(
                [
                    frequency,
                    s11[index].real,
                    s11[index].imag,
                    20 * np.log10(max(abs(s11[index]), 1e-15)),
                    s21[index].real,
                    s21[index].imag,
                    20 * np.log10(max(abs(s21[index]), 1e-15)),
                    s21_phase_deg[index],
                    z_ref[index].real,
                    z_ref[index].imag,
                    voltage_over_incident[index].real,
                    voltage_over_incident[index].imag,
                ]
            )

    relative_impedance_error = np.max(
        np.abs(z_ref.real - z0_analytic) / z0_analytic
    )
    metadata = {
        "description": "OpenEMS FDTD coaxial TEM response",
        "openems_version": openems_version,
        "length_m": args.length_m,
        "epsilon_r": args.epsilon_r,
        "dielectric_loss": "not modeled (lossless PTFE)",
        "conductor_model": "perfect electric conductor",
        "inner_radius_m": inner_mm * unit,
        "dielectric_radius_m": dielectric_mm * unit,
        "outer_conductor_outer_radius_m": outer_mm * unit,
        "s_parameter_reference_impedance_ohm": 50.0,
        "frequency_min_hz": float(frequencies[0]),
        "frequency_max_hz": float(frequencies[-1]),
        "frequency_points": args.frequency_points,
        "solver_max_time_ns": args.max_time_ns,
        "transverse_mesh_mm": transverse_mm,
        "axial_mesh_mm": axial_mm,
        "measurement_plane_offset_m": measurement_shift_mm * unit,
        "measurement_plane_spacing_m": phase_length_m,
        "analytic_characteristic_impedance_ohm": float(z0_analytic),
        "max_relative_real_impedance_error": float(relative_impedance_error),
        "csv": str(args.output),
        "limitations": [
            "Ideal PEC conductors and lossless PTFE omit real cable attenuation.",
            "The finite mesh and fixed solver time are exploratory, not a convergence study.",
            "The field visualization is a TEM reconstruction from the simulated port voltage, not a full-volume field dump.",
        ],
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"CSV: {args.output}")
    print(f"Metadata: {metadata_path}")
    print(f"Analytic Z0: {z0_analytic:.2f} ohm")
    print(f"Max real-Zref relative error: {relative_impedance_error:.1%}")
    print(f"Max S11: {np.max(20 * np.log10(np.maximum(np.abs(s11), 1e-15))):.2f} dB")
    print(f"Min S21: {np.min(20 * np.log10(np.maximum(np.abs(s21), 1e-15))):.2f} dB")


def main():
    generate(_parse_args())


if __name__ == "__main__":
    main()
