import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .physics import coupling_length, worst_case_voltage


def generate_synthetic_dataset(config=None, n=None):
    cfg = config or ExperimentConfig()
    n = n or cfg.monte_carlo_samples
    rng = np.random.default_rng(cfg.seed)
    omega = 2 * np.pi * np.arange(
        cfg.f_min_hz, cfg.f_max_hz + cfg.df_hz * 0.5, cfg.df_hz
    )
    theta = rng.uniform(0, np.pi / 2, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    eta = rng.uniform(0, 2 * np.pi, n)

    rows = []
    for cable in ("unshielded", "shielded"):
        for length in cfg.length_m:
            for height in cfg.height_m:
                for zl in (10.0, 50.0, 180.0, 500.0):
                    zr = 10.0 if cable == "unshielded" else 50.0
                    peaks = []
                    for th, ph, et in zip(theta, phi, eta):
                        coupling = coupling_length(
                            omega, th, ph, et, length, height, zl, zr, cable
                        )
                        peak, _ = worst_case_voltage(
                            coupling, omega, cfg.energy_density
                        )
                        peaks.append(peak)
                    peaks = np.asarray(peaks)
                    rows.append({
                        "cable": cable,
                        "length_m": length,
                        "height_m": height,
                        "zl_ohm": zl,
                        "zr_ohm": zr,
                        "peak_mean_v": peaks.mean(),
                        "peak_median_v": np.median(peaks),
                        "peak_std_v": peaks.std(),
                        "peak_p95_v": np.quantile(peaks, 0.95),
                        "peak_max_v": peaks.max(),
                    })
    return pd.DataFrame(rows)
