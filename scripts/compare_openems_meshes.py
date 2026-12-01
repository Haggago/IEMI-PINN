#!/usr/bin/env python3
"""Compare matched OpenEMS responses from two mesh resolutions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .compare_openems_time_windows import (
        _compare_rows,
        _metadata_path,
        _read_complex_rows,
    )
else:
    from compare_openems_time_windows import (
        _compare_rows,
        _metadata_path,
        _read_complex_rows,
    )


def _metadata_matches(coarse: dict, fine: dict) -> dict:
    coarse_parameters = dict(coarse.get("parameters", {}))
    fine_parameters = dict(fine.get("parameters", {}))
    coarse_cells = coarse_parameters.pop("cells_per_wavelength", None)
    fine_cells = fine_parameters.pop("cells_per_wavelength", None)
    parameters_match = (
        coarse_parameters == fine_parameters
        and coarse_cells is not None
        and fine_cells is not None
        and fine_cells > coarse_cells
    )

    coarse_controls = coarse.get("run_controls", {})
    fine_controls = fine.get("run_controls", {})
    cases_match = len(coarse_controls.get("cases", [])) == len(
        fine_controls.get("cases", [])
    )
    if cases_match:
        for coarse_case, fine_case in zip(
            coarse_controls["cases"], fine_controls["cases"]
        ):
            cases_match = cases_match and (
                coarse_case.get("theta_inc_deg")
                == fine_case.get("theta_inc_deg")
                and coarse_case.get("loaded_time_limit_ns")
                == fine_case.get("loaded_time_limit_ns")
                and abs(
                    coarse_case.get("reference_end_time_s", float("inf"))
                    - fine_case.get("reference_end_time_s", float("-inf"))
                )
                <= 2e-10
            )
    time_controls_match = (
        coarse_controls.get("requested_time_limit_ns")
        == fine_controls.get("requested_time_limit_ns")
        and coarse_controls.get("shared_fourier_window")
        is True
        and fine_controls.get("shared_fourier_window") is True
        and cases_match
    )
    solver_match = (
        coarse.get("solver") == fine.get("solver") == "openEMS"
        and coarse.get("openems_version") == fine.get("openems_version")
    )
    return {
        "non_mesh_parameters_match": parameters_match,
        "coarse_cells_per_wavelength": coarse_cells,
        "fine_cells_per_wavelength": fine_cells,
        "time_controls_match": time_controls_match,
        "solver_match": solver_match,
    }


def compare(args: argparse.Namespace) -> dict:
    coarse_response = _read_complex_rows(
        args.coarse_response,
        ("port", "frequency_hz"),
        ("transfer_re_m", "transfer_im_m"),
    )
    fine_response = _read_complex_rows(
        args.fine_response,
        ("port", "frequency_hz"),
        ("transfer_re_m", "transfer_im_m"),
    )
    metrics = {
        "terminal_transfer": _compare_rows(
            coarse_response, fine_response, args.threshold
        )
    }
    if (args.coarse_profile is None) != (args.fine_profile is None):
        raise ValueError("both profile files must be supplied together")
    if args.coarse_profile is not None:
        for name, columns in (
            ("voltage", ("voltage_re_v_s", "voltage_im_v_s")),
            ("current", ("current_re_a_s", "current_im_a_s")),
        ):
            coarse_profile = _read_complex_rows(
                args.coarse_profile,
                ("frequency_hz", "position_m"),
                columns,
                ("incident_e_re_v_s_per_m", "incident_e_im_v_s_per_m"),
            )
            fine_profile = _read_complex_rows(
                args.fine_profile,
                ("frequency_hz", "position_m"),
                columns,
                ("incident_e_re_v_s_per_m", "incident_e_im_v_s_per_m"),
            )
            metrics[f"profile_{name}"] = _compare_rows(
                coarse_profile, fine_profile, args.threshold
            )

    metadata_paths = (
        args.coarse_metadata or _metadata_path(args.coarse_response),
        args.fine_metadata or _metadata_path(args.fine_response),
    )
    coarse_metadata, fine_metadata = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in metadata_paths
    )
    metadata = _metadata_matches(coarse_metadata, fine_metadata)
    result = {
        "threshold": args.threshold,
        "coarse_response": str(args.coarse_response),
        "fine_response": str(args.fine_response),
        "coarse_profile": (
            str(args.coarse_profile)
            if args.coarse_profile is not None
            else None
        ),
        "fine_profile": (
            str(args.fine_profile) if args.fine_profile is not None else None
        ),
        "metadata": metadata,
        "metrics": metrics,
        "passes": all(
            metric["passes_threshold"] for metric in metrics.values()
        )
        and metadata["non_mesh_parameters_match"]
        and metadata["time_controls_match"]
        and metadata["solver_match"],
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-response", type=Path, required=True)
    parser.add_argument("--fine-response", type=Path, required=True)
    parser.add_argument("--coarse-profile", type=Path)
    parser.add_argument("--fine-profile", type=Path)
    parser.add_argument("--coarse-metadata", type=Path)
    parser.add_argument("--fine-metadata", type=Path)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0.0:
        parser.error("--threshold must be finite and positive")
    compare(args)


if __name__ == "__main__":
    main()
