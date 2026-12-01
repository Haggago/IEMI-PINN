#!/usr/bin/env python3
"""Compare OpenEMS response/profile datasets from two observation windows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _complex_relative_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    denominator = np.linalg.norm(reference)
    if not np.isfinite(denominator) or denominator == 0.0:
        raise ValueError("reference response must have a finite nonzero norm")
    return float(np.linalg.norm(candidate - reference) / denominator)


def _read_complex_rows(
    path: Path,
    keys: tuple[str, ...],
    value_columns: tuple[str, str],
    normalization_columns: tuple[str, str] | None = None,
) -> dict[tuple[str, ...], complex]:
    values = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = tuple(row[column] for column in keys)
            if key in values:
                raise ValueError(f"duplicate response key {key} in {path}")
            value = complex(
                float(row[value_columns[0]]),
                float(row[value_columns[1]]),
            )
            if not np.isfinite(value):
                raise ValueError(f"non-finite response for {key} in {path}")
            if normalization_columns is not None:
                normalization = complex(
                    float(row[normalization_columns[0]]),
                    float(row[normalization_columns[1]]),
                )
                if not np.isfinite(normalization) or abs(normalization) == 0.0:
                    raise ValueError(f"invalid incident-field reference for {key}")
                value /= normalization
            values[key] = value
    if not values:
        raise ValueError(f"no response rows in {path}")
    return values


def _compare_rows(
    coarse: dict[tuple[str, ...], complex],
    fine: dict[tuple[str, ...], complex],
    threshold: float,
) -> dict:
    if coarse.keys() != fine.keys():
        missing_in_fine = sorted(coarse.keys() - fine.keys())
        missing_in_coarse = sorted(fine.keys() - coarse.keys())
        raise ValueError(
            "response grids differ: "
            f"missing in fine={missing_in_fine[:5]}, "
            f"missing in coarse={missing_in_coarse[:5]}"
        )
    keys = sorted(coarse)
    coarse_values = np.array([coarse[key] for key in keys])
    fine_values = np.array([fine[key] for key in keys])
    relative_l2 = _complex_relative_l2(coarse_values, fine_values)
    return {
        "samples": len(keys),
        "complex_relative_l2": relative_l2,
        "passes_threshold": relative_l2 <= threshold,
    }


def _metadata_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".metadata.json")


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
    results = {
        "terminal_transfer": _compare_rows(
            coarse_response, fine_response, args.threshold
        )
    }

    if (args.coarse_profile is None) != (args.fine_profile is None):
        raise ValueError("both profile files must be supplied together")
    if args.coarse_profile is not None:
        for name, column_pair in (
            ("voltage", ("voltage_re_v_s", "voltage_im_v_s")),
            ("current", ("current_re_a_s", "current_im_a_s")),
        ):
            coarse_profile = _read_complex_rows(
                args.coarse_profile,
                ("frequency_hz", "position_m"),
                column_pair,
                ("incident_e_re_v_s_per_m", "incident_e_im_v_s_per_m"),
            )
            fine_profile = _read_complex_rows(
                args.fine_profile,
                ("frequency_hz", "position_m"),
                column_pair,
                ("incident_e_re_v_s_per_m", "incident_e_im_v_s_per_m"),
            )
            results[f"profile_{name}"] = _compare_rows(
                coarse_profile, fine_profile, args.threshold
            )

    metadata_paths = (
        args.coarse_metadata or _metadata_path(args.coarse_response),
        args.fine_metadata or _metadata_path(args.fine_response),
    )
    missing_metadata = [str(path) for path in metadata_paths if not path.exists()]
    if missing_metadata:
        raise FileNotFoundError(
            "convergence comparison requires both metadata files: "
            + ", ".join(missing_metadata)
        )
    coarse_metadata, fine_metadata = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in metadata_paths
    )
    parameters_match = (
        coarse_metadata.get("parameters") == fine_metadata.get("parameters")
    )
    solver_match = (
        coarse_metadata.get("solver") == fine_metadata.get("solver")
        and coarse_metadata.get("openems_version")
        == fine_metadata.get("openems_version")
    )
    time_controls_differ = (
        coarse_metadata.get("run_controls")
        != fine_metadata.get("run_controls")
    )
    metadata = {
        "parameters_match": parameters_match,
        "solver_match": solver_match,
        "time_controls_differ": time_controls_differ,
        "coarse_time_controls": coarse_metadata.get("run_controls"),
        "fine_time_controls": fine_metadata.get("run_controls"),
    }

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
        "metrics": results,
        "passes": all(
            metric["passes_threshold"] for metric in results.values()
        )
        and metadata["parameters_match"]
        and metadata["solver_match"]
        and metadata["time_controls_differ"],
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
