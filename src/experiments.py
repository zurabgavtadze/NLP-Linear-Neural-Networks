"""Experiment runners for learning rates and batch sizes."""

from time import perf_counter
from typing import Dict, List, Optional

import torch

from src.data import get_fashion_mnist_dataloaders
from src.model import SoftmaxRegression
from src.train import train_model


def run_learning_rate_experiments(
    learning_rates: List[float],
    batch_size: int,
    epochs: int,
    device: torch.device,
    seed: int = 42,
    data_dir: str = "./data",
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
) -> List[Dict]:
    """
    Run one training session per learning rate.

    Returns list of dictionaries with:
    - learning_rate
    - best_val_loss
    - history
    """
    if not learning_rates:
        raise ValueError("learning_rates must not be empty.")
    if epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")

    results: List[Dict] = []

    for learning_rate in learning_rates:
        print(f"\n[Learning Rate Experiment] lr={learning_rate}, batch_size={batch_size}")
        train_loader, val_loader = get_fashion_mnist_dataloaders(
            batch_size=batch_size,
            seed=seed,
            data_dir=data_dir,
        )
        model = SoftmaxRegression().to(device)
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            max_train_batches=max_train_batches,
            max_val_batches=max_val_batches,
        )

        result = {
            "learning_rate": learning_rate,
            "best_val_loss": float(min(history["val_loss"])),
            "history": history,
        }
        results.append(result)

    return results


def run_batch_size_experiments(
    batch_sizes: List[int],
    learning_rate: float,
    epochs: int,
    device: torch.device,
    seed: int = 42,
    data_dir: str = "./data",
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
) -> List[Dict]:
    """
    Run one training session per batch size.

    Returns list of dictionaries with:
    - batch_size
    - training_time_sec
    - final_val_loss
    - final_val_accuracy
    - best_val_loss
    - best_val_accuracy
    - history
    """
    if not batch_sizes:
        raise ValueError("batch_sizes must not be empty.")
    if epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")

    results: List[Dict] = []

    for batch_size in batch_sizes:
        print(f"\n[Batch Size Experiment] batch_size={batch_size}, lr={learning_rate}")
        train_loader, val_loader = get_fashion_mnist_dataloaders(
            batch_size=batch_size,
            seed=seed,
            data_dir=data_dir,
        )
        model = SoftmaxRegression().to(device)

        start_time = perf_counter()
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            max_train_batches=max_train_batches,
            max_val_batches=max_val_batches,
        )
        elapsed_time = perf_counter() - start_time

        result = {
            "batch_size": batch_size,
            "training_time_sec": float(elapsed_time),
            "final_val_loss": float(history["val_loss"][-1]),
            "final_val_accuracy": float(history["val_accuracy"][-1]),
            "best_val_loss": float(min(history["val_loss"])),
            "best_val_accuracy": float(max(history["val_accuracy"])),
            "history": history,
        }
        results.append(result)

    return results
