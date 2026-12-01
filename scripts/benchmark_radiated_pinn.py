#!/usr/bin/env python3
"""Benchmark one source-conditioned PINN profile against its SciPy IVP teacher."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch

from iemi_pinn.field_to_line import WireOverGround, solve_profile_ivp
from iemi_pinn.radiated_pinn import RadiatedWirePINN, build_case_features


def _processor_name() -> str:
    if sys.platform == "darwin":
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    return platform.processor() or platform.machine()


def _measure(function, repeats: int) -> dict[str, float]:
    samples_ms = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        samples_ms.append((time.perf_counter() - started) * 1e3)
    return {
        "median_ms": statistics.median(samples_ms),
        "mean_ms": statistics.mean(samples_ms),
        "p95_ms": float(np.percentile(samples_ms, 95)),
    }


def benchmark(args: argparse.Namespace) -> dict:
    if args.repeats < 1 or args.warmup < 0 or args.profile_points < 2:
        raise ValueError("repeats and profile_points must be positive; warmup cannot be negative")
    if not np.isfinite(args.frequency_hz) or args.frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be finite and positive")
    if args.torch_threads < 1:
        raise ValueError("torch_threads must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    torch.set_num_threads(args.torch_threads)
    line = WireOverGround(loss_model="lossless")
    positions = np.linspace(0.0, 1.0, args.profile_points)
    theta_rad, phi_rad, eta_rad = np.deg2rad(
        [args.theta_deg, args.phi_deg, args.eta_deg]
    )
    model = RadiatedWirePINN(width=args.width, hidden_layers=args.layers)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    def pinn_call():
        features = build_case_features(
            positions,
            args.frequency_hz,
            theta_rad,
            phi_rad,
            eta_rad,
            line,
        )
        return model(torch.from_numpy(features))

    def ivp_call():
        return solve_profile_ivp(
            args.frequency_hz,
            theta_rad,
            phi_rad,
            eta_rad,
            positions * line.length_m,
            line,
        )

    with torch.inference_mode():
        for _ in range(args.warmup):
            pinn_call()
            ivp_call()
        pinn_timing = _measure(pinn_call, args.repeats)
    ivp_timing = _measure(ivp_call, args.repeats)
    result = {
        "description": (
            "Single-case CPU timing only; excludes model training, OpenEMS "
            "data generation, and any claim of matched predictive accuracy."
        ),
        "configuration": {
            "checkpoint": str(args.checkpoint),
            "frequency_hz": args.frequency_hz,
            "theta_deg": args.theta_deg,
            "phi_deg": args.phi_deg,
            "eta_deg": args.eta_deg,
            "profile_points": args.profile_points,
            "model_width": args.width,
            "model_hidden_layers": args.layers,
            "model_parameters": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "warmup_calls_per_method": args.warmup,
            "timed_calls_per_method": args.repeats,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": _processor_name(),
            "logical_cpus": os.cpu_count(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch_threads": torch.get_num_threads(),
            "device": "CPU",
        },
        "timing": {
            "pinn_feature_build_plus_forward": pinn_timing,
            "solve_ivp_teacher": ivp_timing,
            "median_teacher_over_pinn": (
                ivp_timing["median_ms"] / pinn_timing["median_ms"]
            ),
        },
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "outputs/radiated_source_pinn_phase_comparison/"
            "radiated_source_pinn_pretraining.pt"
        ),
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--frequency-hz", type=float, default=750e6)
    parser.add_argument("--theta-deg", type=float, default=45.0)
    parser.add_argument("--phi-deg", type=float, default=0.0)
    parser.add_argument("--eta-deg", type=float, default=90.0)
    parser.add_argument("--profile-points", type=int, default=33)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()
    try:
        result = benchmark(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
