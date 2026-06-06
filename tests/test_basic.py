"""Basic tests for assignment requirements."""

import torch
from torch import nn

from src.data import get_fashion_mnist_dataloaders
from src.experiments import run_learning_rate_experiments
from src.model import SoftmaxRegression
from src.train import train_model
from src.utils import get_device, set_seed


def test_dataloader_batch_shape() -> None:
    set_seed(42)
    train_loader, _ = get_fashion_mnist_dataloaders(batch_size=32, seed=42)
    images, labels = next(iter(train_loader))

    assert images.shape == (32, 1, 28, 28)
    assert labels.shape == (32,)


def test_model_output_shape() -> None:
    set_seed(42)
    model = SoftmaxRegression()
    dummy_batch = torch.randn(32, 1, 28, 28)
    logits = model(dummy_batch)
    assert logits.shape == (32, 10)


def test_loss_with_logits_and_integer_labels() -> None:
    set_seed(42)
    logits = torch.randn(8, 10)
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, labels)
    assert torch.isfinite(loss).item()


def test_optimizer_step_changes_parameters() -> None:
    set_seed(42)
    device = get_device()
    model = SoftmaxRegression().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    images = torch.randn(16, 1, 28, 28, device=device)
    labels = torch.randint(0, 10, (16,), dtype=torch.long, device=device)

    before = model.linear.weight.detach().clone()
    logits = model(images)
    loss = loss_fn(logits, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    after = model.linear.weight.detach().clone()

    assert not torch.allclose(before, after)


def test_train_model_returns_numeric_metrics() -> None:
    set_seed(42)
    device = get_device()
    train_loader, val_loader = get_fashion_mnist_dataloaders(batch_size=32, seed=42)
    model = SoftmaxRegression().to(device)

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=0.01,
        epochs=1,
        device=device,
        max_train_batches=2,
        max_val_batches=2,
    )

    assert isinstance(history["train_loss"][0], float)
    assert isinstance(history["val_loss"][0], float)
    assert isinstance(history["val_accuracy"][0], float)
    assert len(history["train_loss"]) == 1
    assert len(history["val_loss"]) == 1
    assert len(history["val_accuracy"]) == 1
    assert 0.0 <= history["val_accuracy"][0] <= 1.0


def test_experiment_runner_structure() -> None:
    set_seed(42)
    device = get_device()
    results = run_learning_rate_experiments(
        learning_rates=[0.01],
        batch_size=32,
        epochs=1,
        device=device,
        seed=42,
        max_train_batches=2,
        max_val_batches=2,
    )

    assert isinstance(results, list)
    assert len(results) == 1
    assert "learning_rate" in results[0]
    assert "best_val_loss" in results[0]
    assert "history" in results[0]
    assert isinstance(results[0]["best_val_loss"], float)
    assert isinstance(results[0]["history"]["val_loss"], list)
