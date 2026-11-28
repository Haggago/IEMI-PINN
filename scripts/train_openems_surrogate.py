#!/usr/bin/env python3
"""Fit and evaluate a response surrogate from an OpenEMS dataset."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


REQUIRED_COLUMNS = {
    "theta_inc_deg",
    "frequency_hz",
    "length_m",
    "height_m",
    "wire_radius_m",
    "zl_ohm",
    "zr_ohm",
    "port",
    "transfer_re_m",
    "transfer_im_m",
}


class ResponseMLP(nn.Module):
    def __init__(self, input_dim, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 2),
        )

    def forward(self, x):
        return self.net(x)


def _features(data):
    return np.column_stack(
        (
            data["frequency_hz"].to_numpy() / 1.5e9,
            data["theta_inc_deg"].to_numpy() / 90.0,
            (data["port"] == "right").to_numpy(dtype=float),
            data["length_m"].to_numpy(),
            data["height_m"].to_numpy(),
            data["wire_radius_m"].to_numpy(),
            data["zl_ohm"].to_numpy() / 500.0,
            data["zr_ohm"].to_numpy() / 500.0,
        )
    )


def _targets(data):
    return data[["transfer_re_m", "transfer_im_m"]].to_numpy(dtype=np.float64)


def _score(actual, predicted):
    actual_complex = actual[:, 0] + 1j * actual[:, 1]
    predicted_complex = predicted[:, 0] + 1j * predicted[:, 1]
    magnitude_error = np.abs(predicted_complex) - np.abs(actual_complex)
    complex_error = predicted_complex - actual_complex
    return {
        "complex_component_rmse_m": float(
            np.sqrt(np.mean(np.square(np.abs(complex_error))) / 2)
        ),
        "complex_relative_l2": float(
            np.linalg.norm(complex_error)
            / max(np.linalg.norm(actual_complex), np.finfo(float).eps)
        ),
        "magnitude_mae_m": float(np.mean(np.abs(magnitude_error))),
        "magnitude_rmse_m": float(np.sqrt(np.mean(np.square(magnitude_error)))),
    }


def _fit_ridge(x_train, y_train, alpha=1e-3):
    design = np.column_stack((np.ones(len(x_train)), x_train))
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y_train)


def _predict_ridge(x, coefficients):
    design = np.column_stack((np.ones(len(x)), x))
    return design @ coefficients


def _interpolate_by_angle(data, train_mask, query_mask):
    predictions = np.full((len(data), 2), np.nan)
    for index in np.flatnonzero(query_mask):
        row = data.iloc[index]
        same_condition = (
            (data["frequency_hz"] == row["frequency_hz"])
            & (data["port"] == row["port"])
            & (data["length_m"] == row["length_m"])
            & (data["height_m"] == row["height_m"])
            & (data["wire_radius_m"] == row["wire_radius_m"])
            & (data["zl_ohm"] == row["zl_ohm"])
            & (data["zr_ohm"] == row["zr_ohm"])
        )
        neighbors = data.loc[train_mask & same_condition].sort_values(
            "theta_inc_deg"
        )
        if len(neighbors) < 2:
            raise ValueError(
                "Angle interpolation needs at least two training angles for "
                f"each held-out condition; found {len(neighbors)}."
            )
        for component, column in enumerate(("transfer_re_m", "transfer_im_m")):
            predictions[index, component] = np.interp(
                row["theta_inc_deg"],
                neighbors["theta_inc_deg"],
                neighbors[column],
            )
    return predictions


def _fit_mlp(x_train, y_train, x_val, y_val, seed, epochs):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = ResponseMLP(x_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()
    x_train_tensor = torch.from_numpy(x_train.astype(np.float32))
    y_train_tensor = torch.from_numpy(y_train.astype(np.float32))
    x_val_tensor = torch.from_numpy(x_val.astype(np.float32))
    y_val_tensor = torch.from_numpy(y_val.astype(np.float32))

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = 100
    stale_epochs = 0
    history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        train_loss = criterion(model(x_train_tensor), y_train_tensor)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val_tensor), y_val_tensor).item()
        history.append({
            "epoch": epoch + 1,
            "train_mse_scaled": float(train_loss.item()),
            "validation_mse_scaled": float(val_loss),
        })
        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            best_epoch = epoch + 1
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def _plot_dataset(data, output_path):
    load_cases = sorted(
        data[["zl_ohm", "zr_ohm"]].drop_duplicates().itertuples(index=False, name=None)
    )
    fig, axes = plt.subplots(
        len(load_cases), 2, figsize=(12, 4 * len(load_cases)), squeeze=False,
        sharex=True, sharey=True,
    )
    for row_index, (zl, zr) in enumerate(load_cases):
        load_rows = data[(data["zl_ohm"] == zl) & (data["zr_ohm"] == zr)]
        for col_index, port in enumerate(("left", "right")):
            ax = axes[row_index, col_index]
            port_rows = load_rows[load_rows["port"] == port]
            for theta, group in port_rows.groupby("theta_inc_deg"):
                group = group.sort_values("frequency_hz")
                ax.plot(
                    group["frequency_hz"] / 1e9,
                    group["transfer_magnitude_m"],
                    marker="o",
                    markersize=3,
                    label=f"{theta:g}°",
                )
            ax.set_title(f"ZL={zl:g} Ω, ZR={zr:g} Ω — {port} port")
            ax.set_ylabel("|V/E| (m)")
            ax.grid(True, alpha=0.3)
            ax.legend(title="Incidence θ", ncol=2, fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Frequency (GHz)")
    fig.suptitle("OpenEMS voltage-to-field transfer magnitude")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_test(data, predictions, test_angle, output_path):
    load_cases = sorted(
        data[["zl_ohm", "zr_ohm"]].drop_duplicates().itertuples(index=False, name=None)
    )
    fig, axes = plt.subplots(
        len(load_cases), 2, figsize=(12, 4 * len(load_cases)), squeeze=False,
        sharex=True, sharey=True,
    )
    for row_index, (zl, zr) in enumerate(load_cases):
        for col_index, port in enumerate(("left", "right")):
            ax = axes[row_index, col_index]
            mask = (
                (data["zl_ohm"] == zl)
                & (data["zr_ohm"] == zr)
                & (data["port"] == port)
            )
            group = data.loc[mask].sort_values("frequency_hz")
            indices = group.index.to_numpy()
            actual = group["transfer_magnitude_m"].to_numpy()
            mlp_complex = (
                predictions["mlp"][indices, 0] + 1j * predictions["mlp"][indices, 1]
            )
            ridge_complex = (
                predictions["ridge"][indices, 0]
                + 1j * predictions["ridge"][indices, 1]
            )
            interpolation_complex = (
                predictions["angle_interpolation"][indices, 0]
                + 1j * predictions["angle_interpolation"][indices, 1]
            )
            ax.plot(group["frequency_hz"] / 1e9, actual, "o-", label="OpenEMS")
            ax.plot(
                group["frequency_hz"] / 1e9,
                np.abs(mlp_complex),
                "s--",
                label="MLP",
            )
            ax.plot(
                group["frequency_hz"] / 1e9,
                np.abs(ridge_complex),
                "^:",
                label="Ridge",
            )
            ax.plot(
                group["frequency_hz"] / 1e9,
                np.abs(interpolation_complex),
                "d-.",
                label="Angle interpolation",
            )
            ax.set_title(f"ZL={zl:g} Ω, ZR={zr:g} Ω — {port} port")
            ax.set_ylabel("|V/E| (m)")
            ax.grid(True, alpha=0.3)
            ax.legend()
    for ax in axes[-1, :]:
        ax.set_xlabel("Frequency (GHz)")
    fig.suptitle(f"Held-out angle θ={test_angle:g}°: OpenEMS vs response surrogates")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_history(history, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = [row["epoch"] for row in history]
    ax.semilogy(epochs, [row["train_mse_scaled"] for row in history], label="train")
    ax.semilogy(
        epochs,
        [row["validation_mse_scaled"] for row in history],
        label="validation",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Scaled complex-response MSE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def run(args):
    data = pd.read_csv(args.input)
    missing_columns = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    numeric = data.select_dtypes(include=[np.number]).to_numpy()
    if not np.isfinite(numeric).all():
        raise ValueError("Dataset contains non-finite numeric values.")
    if not set(data["port"].unique()).issubset({"left", "right"}):
        raise ValueError("Port values must be 'left' or 'right'.")

    angles = sorted(data["theta_inc_deg"].unique().tolist())
    if args.validation_angle not in angles or args.test_angle not in angles:
        raise ValueError(
            "Validation and test angles must both exist in the dataset; "
            f"available angles are {angles}."
        )
    if args.validation_angle == args.test_angle:
        raise ValueError("Validation and test angles must be different.")

    validation_mask = data["theta_inc_deg"] == args.validation_angle
    test_mask = data["theta_inc_deg"] == args.test_angle
    train_mask = ~(validation_mask | test_mask)
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    x = _features(data)
    y = _targets(data)
    x_train, x_val, x_test = x[train_mask], x[validation_mask], x[test_mask]
    y_train, y_val, y_test = y[train_mask], y[validation_mask], y[test_mask]

    x_mean = x_train.mean(axis=0)
    x_scale = x_train.std(axis=0)
    x_scale[x_scale < 1e-12] = 1.0
    y_mean = y_train.mean(axis=0)
    y_scale = y_train.std(axis=0)
    y_scale[y_scale < 1e-12] = 1.0
    x_scaled = (x - x_mean) / x_scale
    y_scaled = (y - y_mean) / y_scale

    ridge = _fit_ridge(x_scaled[train_mask], y_scaled[train_mask])
    mlp, history, best_epoch = _fit_mlp(
        x_scaled[train_mask],
        y_scaled[train_mask],
        x_scaled[validation_mask],
        y_scaled[validation_mask],
        args.seed,
        args.epochs,
    )
    with torch.no_grad():
        mlp_scaled = mlp(torch.from_numpy(x_scaled.astype(np.float32))).numpy()
    predictions = {
        "mean": np.tile(y_train.mean(axis=0), (len(data), 1)),
        "ridge": _predict_ridge(x_scaled, ridge) * y_scale + y_mean,
        "mlp": mlp_scaled * y_scale + y_mean,
        "angle_interpolation": _interpolate_by_angle(
            data, train_mask, validation_mask | test_mask
        ),
    }

    metrics = {}
    for split_name, mask in (
        ("validation", validation_mask),
        ("test", test_mask),
    ):
        metrics[split_name] = {
            model_name: _score(y[mask], prediction[mask])
            for model_name, prediction in predictions.items()
        }

    test_indices = np.flatnonzero(test_mask)
    prediction_table = data.loc[test_mask].copy()
    prediction_table["actual_transfer_magnitude_m"] = data.loc[
        test_mask, "transfer_magnitude_m"
    ].to_numpy()
    for model_name in ("mean", "ridge", "mlp", "angle_interpolation"):
        predicted_complex = (
            predictions[model_name][test_mask, 0]
            + 1j * predictions[model_name][test_mask, 1]
        )
        prediction_table[f"{model_name}_transfer_re_m"] = predicted_complex.real
        prediction_table[f"{model_name}_transfer_im_m"] = predicted_complex.imag
        prediction_table[f"{model_name}_transfer_magnitude_m"] = np.abs(predicted_complex)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _plot_dataset(data, args.output_dir / "openems_sweep_transfer.png")
    _plot_test(
        data.iloc[test_indices].reset_index(drop=True),
        {
            name: values[test_mask]
            for name, values in predictions.items()
        },
        args.test_angle,
        args.output_dir / "openems_surrogate_test.png",
    )
    _plot_history(history, args.output_dir / "openems_surrogate_training.png")
    prediction_table.to_csv(
        args.output_dir / "openems_surrogate_test_predictions.csv",
        index=False,
        lineterminator="\n",
    )
    (args.output_dir / "openems_surrogate_metrics.json").write_text(
        json.dumps(
            {
                "input": str(args.input),
                "method": "supervised MLP response surrogate; not the PDE PINN",
                "target": "complex voltage-to-incident-field transfer function (m)",
                "feature_names": [
                    "frequency_hz/1.5e9",
                    "theta_inc_deg/90",
                    "port_is_right",
                    "length_m",
                    "height_m",
                    "wire_radius_m",
                    "zl_ohm/500",
                    "zr_ohm/500",
                ],
                "split_by_incidence_angle": {
                    "train_angles_deg": [
                        angle for angle in angles
                        if angle not in (args.validation_angle, args.test_angle)
                    ],
                    "validation_angle_deg": args.validation_angle,
                    "test_angle_deg": args.test_angle,
                    "rows": {
                        "train": int(train_mask.sum()),
                        "validation": int(validation_mask.sum()),
                        "test": int(test_mask.sum()),
                    },
                },
                "best_epoch": best_epoch,
                "metrics": metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "openems_surrogate_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "input_mean": torch.from_numpy(x_mean),
            "input_scale": torch.from_numpy(x_scale),
            "target_mean": torch.from_numpy(y_mean),
            "target_scale": torch.from_numpy(y_scale),
        },
        args.output_dir / "openems_surrogate.pt",
    )
    print(json.dumps(metrics["test"], indent=2))
    print(f"Results written to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("data/openems_wire_response_expanded.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/openems_surrogate"))
    parser.add_argument("--validation-angle", type=float, default=45.0)
    parser.add_argument("--test-angle", type=float, default=75.0)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
