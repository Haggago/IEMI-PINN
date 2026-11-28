#!/usr/bin/env python3
import json
from pathlib import Path

import torch

from iemi_pinn.model import CablePINN
from iemi_pinn.evaluation import sample_prediction


def main():
    checkpoint = Path("outputs/pinn.pt")
    config_path = Path("outputs/model_config.json")
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        config = {"hidden_width": 64, "hidden_layers": 5}
    model = CablePINN(config["hidden_width"], config["hidden_layers"])
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    prediction = sample_prediction(model)
    result = {"prediction_real_v_imag_v_real_i_imag_i": prediction.tolist()}
    Path("outputs").mkdir(parents=True, exist_ok=True)
    with open("outputs/evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
