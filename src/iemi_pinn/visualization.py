import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_cdf(df, group_column, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, sub in df.groupby(group_column):
        values = sub["peak_max_v"].sort_values().to_numpy()
        cdf = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, cdf, marker="o", label=str(key))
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
