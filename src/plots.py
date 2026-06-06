"""Plotting utilities."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def plot_learning_rate_vs_best_val_loss(results: List[Dict], output_path: Path) -> None:
    """Plot learning rate (x) vs best validation loss (y)."""
    learning_rates = [result["learning_rate"] for result in results]
    best_val_losses = [result["best_val_loss"] for result in results]

    plt.figure(figsize=(8, 5))
    plt.plot(learning_rates, best_val_losses, marker="o")
    plt.xscale("log")
    plt.xlabel("Learning Rate (log scale)")
    plt.ylabel("Best Validation Loss")
    plt.title("Learning Rate vs Best Validation Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_loss_curves(history: Dict[str, List[float]], output_path: Path, title: str) -> None:
    """Plot train loss and validation loss across epochs."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
