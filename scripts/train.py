#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from iemi_pinn.model import CablePINN
from iemi_pinn.training import make_collocation, save_checkpoint, train_pinn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = CablePINN(args.width, args.layers)
    collocation = make_collocation(args.points)
    history = train_pinn(model, collocation, args.epochs)
    save_checkpoint(model, output / "pinn.pt")
    with open(output / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f)
    with open(output / "model_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "hidden_width": args.width,
            "hidden_layers": args.layers,
        }, f)
    print(output / "pinn.pt")


if __name__ == "__main__":
    main()
