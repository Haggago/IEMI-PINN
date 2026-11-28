#!/usr/bin/env python3
import argparse
from pathlib import Path

from iemi_pinn.config import ExperimentConfig
from iemi_pinn.data import generate_synthetic_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_coupling.csv")
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(ExperimentConfig(), args.samples)
    df.to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
