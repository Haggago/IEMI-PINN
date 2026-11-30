#!/usr/bin/python3
from pathlib import Path

import pandas as pd

from iemi_pinn.config import ExperimentConfig
from iemi_pinn.data import generate_peak_samples, generate_synthetic_dataset
from iemi_pinn.visualization import plot_cdf


def main():
    output = Path("outputs")
    output.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig()
    summary = generate_synthetic_dataset(config)
    summary.to_csv(output / "sensitivity.csv", index=False)

    cable_cases = [
        {
            "cable": cable,
            "length_m": 1.0,
            "height_m": 0.01,
            "zl_ohm": 50.0,
            "zr_ohm": 50.0,
        }
        for cable in ("unshielded", "shielded")
    ]
    cable_samples = generate_peak_samples(config, cases=cable_cases)
    cable_samples.to_csv(output / "cdf_cable_samples.csv", index=False)
    plot_cdf(cable_samples, "cable", output / "cdf_cable.png")

    for cable, zr in (("unshielded", 10.0), ("shielded", 50.0)):
        cases = [
            {
                "cable": cable,
                "length_m": length,
                "height_m": 0.01,
                "zl_ohm": 50.0,
                "zr_ohm": zr,
            }
            for length in config.length_m
        ]
        samples = generate_peak_samples(config, cases=cases)
        samples.to_csv(output / f"cdf_{cable}_length_samples.csv", index=False)
        plot_cdf(
            samples,
            "length_m",
            output / f"cdf_{cable}_length.png",
        )


if __name__ == "__main__":
    main()
