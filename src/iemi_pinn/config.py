from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ExperimentConfig:
    f_min_hz: float = 300e6
    f_max_hz: float = 1.5e9
    df_hz: float = 30e6
    energy_density: float = 1e-3
    t0_s: float = 16.7e-9
    length_m: Tuple[float, ...] = (1.0, 1.5, 2.0)
    height_m: Tuple[float, ...] = (0.01, 0.02, 0.03)
    seed: int = 2026
    monte_carlo_samples: int = 1000
    epochs: int = 3000
    learning_rate: float = 2e-3
    hidden_width: int = 64
    hidden_layers: int = 5
    collocation_points: int = 8192
