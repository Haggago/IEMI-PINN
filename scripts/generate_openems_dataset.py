#!/usr/bin/env python3
"""Generate frequency-resolved induced-voltage data with OpenEMS."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def plane_wave_vectors(theta_deg, phi_deg):
    """Return propagation and p-polarization vectors for an overhead wave."""
    theta, phi = np.deg2rad([theta_deg, phi_deg])
    k_dir = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        -np.cos(theta),
    ])
    e_dir = np.array([
        np.cos(theta) * np.cos(phi),
        np.cos(theta) * np.sin(phi),
        np.sin(theta),
    ])
    return k_dir, e_dir


def _mesh_lines(low, high, max_step, fine_lines=()):
    regular = np.arange(low, high + max_step * 0.5, max_step)
    return np.unique(np.concatenate(([low, high], regular, fine_lines)))


def _profile_probe_positions(length_m, point_count):
    if not np.isfinite(length_m) or length_m <= 0.0:
        raise ValueError("length_m must be finite and positive")
    if point_count < 2:
        raise ValueError("profile_points must be at least 2")
    return -0.5 * length_m + (
        np.arange(1, point_count + 1, dtype=np.float64)
        * length_m
        / (point_count + 1)
    )


def _paired_time_limit_ns(requested_max_time_ns, reference_end_time_s):
    if requested_max_time_ns is not None:
        return requested_max_time_ns
    if not np.isfinite(reference_end_time_s) or reference_end_time_s <= 0.0:
        raise ValueError("reference end time must be finite and positive")
    return reference_end_time_s * 1e9


def _build_simulation(
    theta_deg, phi_deg, length_m, height_m, wire_radius_m, zl_ohm, zr_ohm,
    f_min_hz, f_max_hz, cells_per_wavelength, wire_shape, include_wire,
    sim_path, max_time_ns, profile_positions=(),
):
    try:
        from CSXCAD import ContinuousStructure
        from openEMS import openEMS
    except ImportError as exc:
        raise RuntimeError(
            "OpenEMS Python bindings are missing. Install OpenEMS and run this "
            "script with its Python environment activated."
        ) from exc

    f_center = (f_min_hz + f_max_hz) / 2
    f_cutoff = (f_max_hz - f_min_hz) / 2
    max_step = 299792458.0 / (cells_per_wavelength * f_max_hz)
    ground_thickness = wire_radius_m
    x_extent = length_m / 2 + 0.35
    y_extent = 0.35
    z_min = -0.25
    z_max = height_m + 0.25
    k_dir, e_dir = plane_wave_vectors(theta_deg, phi_deg)

    if max_time_ns is None:
        fdtd = openEMS(EndCriteria=1e-4)
    else:
        fdtd = openEMS(EndCriteria=0, MaxTime=max_time_ns * 1e-9)
    fdtd.SetGaussExcite(f_center, f_cutoff)
    fdtd.SetBoundaryCond(["PML_8"] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1)

    if wire_shape == "cylinder":
        fine_step = wire_radius_m / 2
        fine_y = np.arange(-3 * wire_radius_m, 3.01 * wire_radius_m, fine_step)
        fine_z = height_m + fine_y
    else:
        fine_y = fine_z = []
    profile_y = (
        [-wire_radius_m, 0.0, wire_radius_m]
        if len(profile_positions) and wire_shape == "rectangular"
        else []
    )
    profile_z = (
        [
            height_m - wire_radius_m,
            height_m,
            height_m + wire_radius_m,
        ]
        if profile_y
        else []
    )
    mesh.SetLines(
        "x",
        _mesh_lines(
            -x_extent,
            x_extent,
            max_step,
            [-length_m / 2, length_m / 2, *profile_positions],
        ),
    )
    mesh.SetLines(
        "y",
        _mesh_lines(
            -y_extent,
            y_extent,
            max_step,
            np.concatenate((fine_y, profile_y)),
        ),
    )
    mesh.SetLines(
        "z",
        _mesh_lines(
            z_min,
            z_max,
            max_step,
            np.concatenate(
                ([-ground_thickness, 0.0], fine_z, profile_z)
            ),
        ),
    )
    for axis in "xyz":
        mesh.SmoothMeshLines(axis, max_step)

    ground = csx.AddMetal("pec_ground")
    ground.AddBox(
        [-length_m / 2 - 0.1, -0.2, -ground_thickness],
        [length_m / 2 + 0.1, 0.2, 0.0],
        priority=1,
    )

    if include_wire:
        wire = csx.AddMetal("pec_wire")
        if wire_shape == "cylinder":
            wire.AddCylinder(
                [-length_m / 2, 0.0, height_m],
                [length_m / 2, 0.0, height_m],
                wire_radius_m,
                priority=2,
            )
        else:
            wire.AddBox(
                [-length_m / 2, -wire_radius_m, height_m - wire_radius_m],
                [length_m / 2, wire_radius_m, height_m + wire_radius_m],
                priority=2,
            )
        ports = [
            fdtd.AddLumpedPort(
                1,
                zl_ohm,
                [-length_m / 2, 0.0, -ground_thickness],
                [-length_m / 2, 0.0, height_m],
                "z",
                excite=0,
                priority=10,
                edges2grid="z",
            ),
            fdtd.AddLumpedPort(
                2,
                zr_ohm,
                [length_m / 2, 0.0, -ground_thickness],
                [length_m / 2, 0.0, height_m],
                "z",
                excite=0,
                priority=10,
                edges2grid="z",
            ),
        ]
        profile_probes = []
        for index, position_m in enumerate(profile_positions):
            voltage_name = f"profile_voltage_{index:03d}"
            current_name = f"profile_current_{index:03d}"
            voltage_probe = csx.AddProbe(
                voltage_name, p_type=0, weight=-1
            )
            voltage_probe.AddBox(
                [position_m, 0.0, 0.0],
                [position_m, 0.0, height_m],
            )
            current_probe = csx.AddProbe(
                current_name, p_type=1, weight=1, norm_dir=0
            )
            current_probe.AddBox(
                [
                    position_m,
                    -wire_radius_m,
                    height_m - wire_radius_m,
                ],
                [
                    position_m,
                    wire_radius_m,
                    height_m + wire_radius_m,
                ],
            )
            profile_probes.append(
                {
                    "position_m": float(position_m),
                    "voltage_name": voltage_name,
                    "current_name": current_name,
                }
            )
    else:
        csx.AddProbe("incident_e", p_type=2).AddPoint([0.0, 0.0, height_m])
        ports = []
        profile_probes = []

    plane_wave = csx.AddExcitation("plane_wave", exc_type=10, exc_val=e_dir)
    plane_wave.SetPropagationDir(k_dir)
    plane_wave.SetFrequency(f_center)
    plane_wave.AddBox(
        [-length_m / 2 - 0.2, -0.25, -0.15],
        [length_m / 2 + 0.2, 0.25, height_m + 0.15],
    )

    sim_path.mkdir(parents=True, exist_ok=True)
    working_directory = Path.cwd()
    try:
        fdtd.Run(str(sim_path), cleanup=True)
    finally:
        os.chdir(working_directory)
    return ports, e_dir, profile_probes


def generate_dataset(args):
    try:
        from openEMS import __version__ as openems_version
        from openEMS.utilities import DFT_time2freq
    except ImportError as exc:
        raise RuntimeError(
            "OpenEMS Python bindings are missing. Activate the OpenEMS "
            "environment before running this script."
        ) from exc

    frequencies = np.linspace(args.f_min_hz, args.f_max_hz, args.frequency_points)
    rows = []
    profile_rows = []
    run_controls = []
    if args.profiles_output is not None:
        profile_positions = _profile_probe_positions(
            args.length_m, args.profile_points
        )
    elif args.profile_points:
        raise ValueError("--profile-points requires --profiles-output")
    else:
        profile_positions = ()
    with tempfile.TemporaryDirectory(prefix="iemi-openems-") as temp_dir:
        temp_path = Path(temp_dir)
        for case_index, theta_deg in enumerate(args.theta_deg):
            case_path = temp_path / f"case_{case_index:03d}"
            reference_path = case_path / "reference"
            _build_simulation(
                theta_deg,
                args.phi_deg,
                args.length_m,
                args.height_m,
                args.wire_radius_m,
                args.zl_ohm,
                args.zr_ohm,
                args.f_min_hz,
                args.f_max_hz,
                args.cells_per_wavelength,
                args.wire_shape,
                False,
                reference_path,
                args.max_time_ns,
                profile_positions=profile_positions,
            )
            incident_data = np.loadtxt(
                reference_path / "incident_e", comments="%"
            )
            incident_field = incident_data[:, 1:4] @ plane_wave_vectors(
                theta_deg, args.phi_deg
            )[1]
            reference_end_time_s = float(incident_data[-1, 0])
            loaded_time_limit_ns = _paired_time_limit_ns(
                args.max_time_ns, reference_end_time_s
            )
            incident_spectrum = DFT_time2freq(
                incident_data[:, 0], incident_field, frequencies
            )
            if np.any(np.abs(incident_spectrum) <= np.max(
                np.abs(incident_spectrum)
            ) * 1e-10):
                raise ValueError(
                    f"Incident-field spectrum is too small for theta="
                    f"{theta_deg} degrees; reduce the frequency band or "
                    "increase the frequency resolution."
                )

            print(f"Simulating theta={theta_deg:g}, phi={args.phi_deg:g} deg")
            loaded_path = case_path / "loaded_wire"
            ports, _, profile_probes = _build_simulation(
                theta_deg,
                args.phi_deg,
                args.length_m,
                args.height_m,
                args.wire_radius_m,
                args.zl_ohm,
                args.zr_ohm,
                args.f_min_hz,
                args.f_max_hz,
                args.cells_per_wavelength,
                args.wire_shape,
                True,
                loaded_path,
                loaded_time_limit_ns,
                profile_positions=profile_positions,
            )
            run_controls.append(
                {
                    "theta_inc_deg": float(theta_deg),
                    "reference_end_time_s": reference_end_time_s,
                    "loaded_time_limit_ns": loaded_time_limit_ns,
                    "reference_end_criteria": (
                        0 if args.max_time_ns is not None else 1e-4
                    ),
                    "loaded_end_criteria": 0,
                }
            )
            for port, port_name in zip(ports, ("left", "right")):
                port.CalcPort(str(loaded_path), frequencies)
                voltage_spectrum = np.asarray(port.uf_tot)
                current_spectrum = np.asarray(port.if_tot)
                transfer = voltage_spectrum / incident_spectrum
                for index, frequency_hz in enumerate(frequencies):
                    rows.append({
                        "theta_inc_deg": theta_deg,
                        "phi_inc_deg": args.phi_deg,
                        "polarization": "p",
                        "length_m": args.length_m,
                        "height_m": args.height_m,
                        "wire_radius_m": args.wire_radius_m,
                        "zl_ohm": args.zl_ohm,
                        "zr_ohm": args.zr_ohm,
                        "port": port_name,
                        "frequency_hz": frequency_hz,
                        "incident_e_re_v_s_per_m": incident_spectrum[index].real,
                        "incident_e_im_v_s_per_m": incident_spectrum[index].imag,
                        "voltage_re_v_s": voltage_spectrum[index].real,
                        "voltage_im_v_s": voltage_spectrum[index].imag,
                        "current_re_a_s": current_spectrum[index].real,
                        "current_im_a_s": current_spectrum[index].imag,
                        "transfer_re_m": transfer[index].real,
                        "transfer_im_m": transfer[index].imag,
                        "transfer_magnitude_m": abs(transfer[index]),
                    })
            for probe in profile_probes:
                voltage_data = np.loadtxt(
                    loaded_path / probe["voltage_name"], comments="%"
                )
                current_data = np.loadtxt(
                    loaded_path / probe["current_name"], comments="%"
                )
                if (
                    voltage_data.ndim != 2
                    or current_data.ndim != 2
                    or voltage_data.shape[1] < 2
                    or current_data.shape[1] < 2
                ):
                    raise RuntimeError(
                        "OpenEMS profile probes must contain time and scalar "
                        "voltage/current columns"
                    )
                voltage_profile = DFT_time2freq(
                    voltage_data[:, 0], voltage_data[:, 1], frequencies
                )
                current_profile = DFT_time2freq(
                    current_data[:, 0], current_data[:, 1], frequencies
                )
                for index, frequency_hz in enumerate(frequencies):
                    profile_rows.append(
                        {
                            "theta_inc_deg": theta_deg,
                            "phi_inc_deg": args.phi_deg,
                            "polarization": "p",
                            "length_m": args.length_m,
                            "height_m": args.height_m,
                            "wire_radius_m": args.wire_radius_m,
                            "zl_ohm": args.zl_ohm,
                            "zr_ohm": args.zr_ohm,
                            "position_m": probe["position_m"],
                            "frequency_hz": frequency_hz,
                            "incident_e_re_v_s_per_m": incident_spectrum[
                                index
                            ].real,
                            "incident_e_im_v_s_per_m": incident_spectrum[
                                index
                            ].imag,
                            "voltage_re_v_s": voltage_profile[index].real,
                            "voltage_im_v_s": voltage_profile[index].imag,
                            "current_re_a_s": current_profile[index].real,
                            "current_im_a_s": current_profile[index].imag,
                        }
                    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    if args.profiles_output is not None:
        args.profiles_output.parent.mkdir(
            parents=True, exist_ok=True
        )
        with args.profiles_output.open(
            "w", newline="", encoding="utf-8"
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=profile_rows[0].keys(),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(profile_rows)

    metadata = {
        "solver": "openEMS",
        "openems_version": openems_version,
        "diagnostic_status": "not_convergence_certified",
        "scope": "single unshielded PEC wire above finite PEC ground plane",
        "geometry_units": "m",
        "frequency_units": "Hz",
        "fourier_outputs": "single-sided DFT; V/E transfer has units of m",
        "profile_probe_convention": (
            "Voltage probes span ground-to-wire with weight -1; current "
            "probes integrate through the wire cross-section in +x."
        ),
        "profile_output_units": {
            "voltage": "V s",
            "current": "A s",
            "incident_field": "V s/m",
        },
        "angle_convention": (
            "theta is from downward ground normal toward the horizon; phi is "
            "azimuth about z; p-polarization lies in the incidence plane"
        ),
        "assumptions": [
            f"Wire has a perfect-conductor {args.wire_shape} cross-section in air.",
            "Ground is a finite perfect-conductor plate.",
            "Both wire ends are resistively terminated to the ground plane.",
            "Incident plane-wave field is normalized by a reference run with "
            "the same ground but no wire.",
            "This prototype does not model a shielded cable, braid, material "
            "losses, or the paper's exact angular convention.",
            (
                "The rectangular bar is a coarse pilot approximation, not "
                "equivalent to a circular wire."
                if args.wire_shape == "rectangular"
                else "Mesh is locally refined to half the wire radius."
            ),
            f"Maximum mesh spacing is lambda/{args.cells_per_wavelength} "
            "at the upper frequency; mesh-convergence is required before "
            "treating values as validated measurements.",
        ],
        "run_controls": {
            "requested_time_limit_ns": args.max_time_ns,
            "shared_fourier_window": True,
            "time_limit_note": (
                "Reference and loaded runs use the same end time for their "
                "DFTs. If no time limit is supplied, the reference run uses "
                "the 1e-4 energy-decay criterion and the loaded run is "
                "limited to that reference end time; loaded-run decay must "
                "be checked separately."
            ),
            "cases": run_controls,
        },
        "parameters": {
            "theta_inc_deg": args.theta_deg,
            "phi_inc_deg": args.phi_deg,
            "length_m": args.length_m,
            "height_m": args.height_m,
            "wire_radius_m": args.wire_radius_m,
            "wire_shape": args.wire_shape,
            "cells_per_wavelength": args.cells_per_wavelength,
            "zl_ohm": args.zl_ohm,
            "zr_ohm": args.zr_ohm,
            "f_min_hz": args.f_min_hz,
            "f_max_hz": args.f_max_hz,
            "frequency_points": args.frequency_points,
        },
        "rows": len(rows),
        "profile_rows": len(profile_rows),
        "profile_positions_m": [
            probe["position_m"] for probe in profile_probes
        ] if profile_rows else [],
        "profiles_output": (
            str(args.profiles_output) if args.profiles_output is not None else None
        ),
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} frequency-response rows to {args.output}")
    if args.profiles_output is not None:
        print(
            f"Wrote {len(profile_rows)} spatial profile rows to "
            f"{args.profiles_output}"
        )
    print(f"Wrote simulation assumptions to {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/openems_wire_response.csv"))
    parser.add_argument("--theta-deg", type=float, nargs="+", default=[0.0, 45.0, 75.0])
    parser.add_argument("--phi-deg", type=float, default=0.0)
    parser.add_argument("--length-m", type=float, default=1.0)
    parser.add_argument("--height-m", type=float, default=0.02)
    parser.add_argument("--wire-radius-m", type=float, default=0.001)
    parser.add_argument("--zl-ohm", type=float, default=50.0)
    parser.add_argument("--zr-ohm", type=float, default=50.0)
    parser.add_argument("--f-min-hz", type=float, default=300e6)
    parser.add_argument("--f-max-hz", type=float, default=1.5e9)
    parser.add_argument("--frequency-points", type=int, default=41)
    parser.add_argument("--cells-per-wavelength", type=int, default=20)
    parser.add_argument(
        "--profile-points",
        type=int,
        default=0,
        help="Number of interior axial voltage/current probe stations",
    )
    parser.add_argument(
        "--profiles-output",
        type=Path,
        help="Optional CSV path for complex axial voltage/current profiles",
    )
    parser.add_argument(
        "--wire-shape",
        choices=("cylinder", "rectangular"),
        default="cylinder",
        help="Rectangular cross-section avoids cylinder-driven refinement in coarse pilots.",
    )
    parser.add_argument(
        "--max-time-ns",
        type=float,
        help="Stop at a fixed simulation duration (disables energy-decay stopping).",
    )
    args = parser.parse_args()
    if any(not 0 <= theta <= 90 for theta in args.theta_deg):
        parser.error("--theta-deg values must be between 0 and 90 degrees")
    if args.length_m <= 0 or args.wire_radius_m <= 0:
        parser.error("--length-m and --wire-radius-m must be positive")
    if args.height_m <= args.wire_radius_m:
        parser.error("--height-m must be greater than --wire-radius-m")
    if args.zl_ohm <= 0 or args.zr_ohm <= 0:
        parser.error("terminal resistances must be positive")
    if args.f_min_hz <= 0 or args.f_max_hz <= args.f_min_hz:
        parser.error("frequency limits must satisfy 0 < minimum < maximum")
    if args.frequency_points < 2:
        parser.error("--frequency-points must be at least 2")
    if args.cells_per_wavelength < 2:
        parser.error("--cells-per-wavelength must be at least 2")
    if args.max_time_ns is not None and args.max_time_ns <= 0:
        parser.error("--max-time-ns must be positive")
    if args.profiles_output is None and args.profile_points:
        parser.error("--profile-points requires --profiles-output")
    if args.profiles_output is not None and args.profile_points < 2:
        parser.error("--profile-points must be at least 2")
    generate_dataset(args)


if __name__ == "__main__":
    main()
