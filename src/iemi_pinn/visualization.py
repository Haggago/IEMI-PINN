import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_cdf(df, group_column, output_path):
    if "peak_v" not in df.columns:
        raise ValueError(
            "plot_cdf requires individual angle-sample values in the 'peak_v' column"
        )
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, sub in df.groupby(group_column):
        values = sub["peak_v"].sort_values().to_numpy()
        if values.size == 0:
            continue
        cdf = np.arange(1, len(values) + 1) / len(values)
        ax.step(values, cdf, where="post", label=str(key))
    ax.set_xlabel("Worst-case peak voltage (V)")
    ax.set_ylabel("Empirical CDF")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_training_history(history, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy([row["epoch"] for row in history],
                [row["loss"] for row in history], label="total")
    ax.semilogy([row["epoch"] for row in history],
                [row["pde"] for row in history], label="PDE")
    ax.semilogy([row["epoch"] for row in history],
                [row["data"] for row in history], label="data")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
