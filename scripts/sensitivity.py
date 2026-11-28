#!/usr/bin/python3
from pathlib import Path

import pandas as pd

from iemi_pinn.data import generate_synthetic_dataset
from iemi_pinn.visualization import plot_cdf


def main():
    df = generate_synthetic_dataset(n=1000)
    Path("outputs").mkdir(parents=True, exist_ok=True)
    df.to_csv("outputs/sensitivity.csv", index=False)
    plot_cdf(df, "cable", "outputs/cdf_cable.png")
    plot_cdf(df[df["cable"] == "unshielded"], "length_m",
              "outputs/cdf_unshielded_length.png")
    plot_cdf(df[df["cable"] == "shielded"], "length_m",
              "outputs/cdf_shielded_length.png")


if __name__ == "__main__":
    main()
