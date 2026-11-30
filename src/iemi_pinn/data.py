import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .physics import coupling_length, worst_case_voltage


def _frequency_grid(config):
    frequencies = np.arange(
        config.f_min_hz,
        config.f_max_hz + config.df_hz * 0.5,
        config.df_hz,
    )
    return 2 * np.pi * frequencies


def _case_peaks(omega, theta, phi, eta, case, energy_density):
    peaks = np.empty(len(theta), dtype=np.float64)
    for index, (th, ph, et) in enumerate(zip(theta, phi, eta)):
        coupling = coupling_length(
            omega,
            th,
            ph,
            et,
            case["length_m"],
            case["height_m"],
            case["zl_ohm"],
            case["zr_ohm"],
            case["cable"],
        )
        peaks[index] = worst_case_voltage(
            coupling, omega, energy_density
        )[0]
    return peaks


def generate_peak_samples(config=None, n=None, cases=None):
    """Return one worst-case peak per sampled angle tuple and physical case.

    The default cases compare cable types with common 50-ohm terminations at
    fixed height and sweep length. These are synthetic-model angle ensembles,
    not paper solver outputs.
    """
    cfg = config or ExperimentConfig()
    n = cfg.monte_carlo_samples if n is None else n
    if n < 1:
        raise ValueError("n must be a positive number of angle samples")
    if cases is None:
        cases = []
        for cable in ("unshielded", "shielded"):
            for length in cfg.length_m:
                cases.append({
                    "cable": cable,
                    "length_m": length,
                    "height_m": cfg.height_m[0],
                    "zl_ohm": 50.0,
                    "zr_ohm": 50.0,
                })
    if not cases:
        raise ValueError("at least one case is required")

    rng = np.random.default_rng(cfg.seed)
    theta = rng.uniform(0, np.pi / 2, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    eta = rng.uniform(0, 2 * np.pi, n)
    omega = _frequency_grid(cfg)
    frames = []
    for case in cases:
        peaks = _case_peaks(
            omega, theta, phi, eta, case, cfg.energy_density
        )
        frames.append(pd.DataFrame({
            "sample_id": np.arange(n),
            "theta_rad": theta,
            "phi_rad": phi,
            "eta_rad": eta,
            **case,
            "peak_v": peaks,
        }))
    return pd.concat(frames, ignore_index=True)


def generate_synthetic_dataset(config=None, n=None):
    cfg = config or ExperimentConfig()
    n = cfg.monte_carlo_samples if n is None else n
    if n < 1:
        raise ValueError("n must be a positive number of angle samples")
    rng = np.random.default_rng(cfg.seed)
    omega = _frequency_grid(cfg)
    theta = rng.uniform(0, np.pi / 2, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    eta = rng.uniform(0, 2 * np.pi, n)

    rows = []
    for cable in ("unshielded", "shielded"):
        for length in cfg.length_m:
            for height in cfg.height_m:
                for zl in (10.0, 50.0, 180.0, 500.0):
                    zr = 10.0 if cable == "unshielded" else 50.0
                    case = {
                        "cable": cable,
                        "length_m": length,
                        "height_m": height,
                        "zl_ohm": zl,
                        "zr_ohm": zr,
                    }
                    peaks = _case_peaks(
                        omega, theta, phi, eta, case, cfg.energy_density
                    )
                    rows.append({
                        **case,
                        "peak_mean_v": peaks.mean(),
                        "peak_median_v": np.median(peaks),
                        "peak_std_v": peaks.std(),
                        "peak_p95_v": np.quantile(peaks, 0.95),
                        "peak_max_v": peaks.max(),
                    })
    return pd.DataFrame(rows)
