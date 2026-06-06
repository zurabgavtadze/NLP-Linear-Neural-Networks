"""Run all assignment experiments end-to-end."""

from pathlib import Path

from src.experiments import run_batch_size_experiments, run_learning_rate_experiments
from src.plots import plot_learning_rate_vs_best_val_loss, plot_loss_curves
from src.utils import get_device, set_seed


def main() -> None:
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    data_dir = "./data"
    learning_rates = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
    batch_sizes = [16, 32, 64, 128, 256]
    epochs = 5

    # Part 2A: learning-rate experiments (exactly 5 epochs per run)
    lr_results = run_learning_rate_experiments(
        learning_rates=learning_rates,
        batch_size=64,
        epochs=epochs,
        device=device,
        seed=42,
        data_dir=data_dir,
    )

    print("\nLearning Rate Results (best validation loss):")
    for result in lr_results:
        print(
            f"lr={result['learning_rate']:<5} "
            f"best_val_loss={result['best_val_loss']:.4f}"
        )

    best_lr_result = min(lr_results, key=lambda result: result["best_val_loss"])
    best_lr = best_lr_result["learning_rate"]
    print(f"\nSelected learning rate for batch-size experiments: {best_lr}")

    # Part 2B: batch-size experiments
    batch_results = run_batch_size_experiments(
        batch_sizes=batch_sizes,
        learning_rate=best_lr,
        epochs=epochs,
        device=device,
        seed=42,
        data_dir=data_dir,
    )

    print("\nBatch Size Results:")
    for result in batch_results:
        print(
            f"batch_size={result['batch_size']:<3} "
            f"time={result['training_time_sec']:.2f}s "
            f"final_val_loss={result['final_val_loss']:.4f} "
            f"final_val_acc={result['final_val_accuracy']:.4f}"
        )

    # Part 3: required plots
    output_dir = Path("outputs")
    plot_learning_rate_vs_best_val_loss(
        lr_results, output_dir / "learning_rate_vs_best_val_loss.png"
    )
    plot_loss_curves(
        best_lr_result["history"],
        output_dir / "loss_curves_selected_run.png",
        title=f"Train vs Validation Loss (lr={best_lr}, batch_size=64)",
    )
    print("\nSaved plots in ./outputs/")


if __name__ == "__main__":
    main()
