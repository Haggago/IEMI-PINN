#!/usr/bin/env python3
"""Combine compatible OpenEMS response CSVs from separate load cases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


IDENTITY_COLUMNS = [
    "theta_inc_deg",
    "phi_inc_deg",
    "frequency_hz",
    "port",
    "length_m",
    "height_m",
    "wire_radius_m",
    "zl_ohm",
    "zr_ohm",
]


def aggregate(inputs, output):
    frames = []
    metadata = []
    reference_columns = None
    reference_parameters = None
    for path in inputs:
        frame = pd.read_csv(path)
        metadata_path = path.with_suffix(".metadata.json")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
        details = json.loads(metadata_path.read_text(encoding="utf-8"))
        parameters = details["parameters"]
        comparable_parameters = {
            key: value for key, value in parameters.items()
            if key not in {"zl_ohm", "zr_ohm"}
        }
        if reference_columns is None:
            reference_columns = list(frame.columns)
            reference_parameters = comparable_parameters
        elif list(frame.columns) != reference_columns:
            raise ValueError(f"CSV schema differs in {path}")
        elif comparable_parameters != reference_parameters:
            raise ValueError(f"Simulation parameters differ beyond load values in {path}")
        elif any(
            details.get(key) != metadata[0].get(key)
            for key in (
                "solver",
                "openems_version",
                "scope",
                "geometry_units",
                "frequency_units",
                "fourier_outputs",
                "angle_convention",
                "assumptions",
                "run_controls",
            )
        ):
            raise ValueError(f"Simulation metadata differs in {path}")
        if frame.empty:
            raise ValueError(f"Dataset is empty: {path}")
        if not np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all():
            raise ValueError(f"Dataset contains non-finite numeric values: {path}")
        frames.append(frame)
        metadata.append(details)

    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(IDENTITY_COLUMNS).any():
        raise ValueError("Input datasets contain duplicate simulation rows.")
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False, lineterminator="\n")

    load_cases = (
        combined[["zl_ohm", "zr_ohm"]]
        .drop_duplicates()
        .sort_values(["zl_ohm", "zr_ohm"])
        .to_dict("records")
    )
    merged_metadata = dict(metadata[0])
    merged_metadata["scope"] = (
        "combined unshielded PEC wire over finite PEC ground plane "
        "across multiple load cases"
    )
    merged_metadata["source_files"] = [path.name for path in inputs]
    merged_metadata["load_cases"] = load_cases
    merged_metadata["rows"] = len(combined)
    merged_metadata["parameters"] = reference_parameters
    merged_metadata["parameters"]["load_cases"] = load_cases
    merged_metadata["parameters"]["theta_inc_deg"] = sorted(
        combined["theta_inc_deg"].unique().tolist()
    )
    merged_metadata["run_controls"] = metadata[0]["run_controls"]
    metadata_output = output.with_suffix(".metadata.json")
    metadata_output.write_text(
        json.dumps(merged_metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(combined)} rows to {output}")
    print(f"Wrote aggregate metadata to {metadata_output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("data/openems_wire_response_expanded.csv")
    )
    args = parser.parse_args()
    if len(args.input) < 2:
        parser.error("Provide at least two input files to aggregate.")
    aggregate(args.input, args.output)


if __name__ == "__main__":
    main()
