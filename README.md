# Softmax Regression on Fashion-MNIST

Simple PyTorch project that trains a softmax regression classifier on Fashion-MNIST, compares key hyperparameters, and visualizes the results.

## Summary

This repo demonstrates a clean end-to-end machine learning workflow: data loading, model training, experiment tracking, and result visualization. The implementation follows the classic linear classification setup and keeps the code intentionally small and easy to inspect.

## Features

- Loads Fashion-MNIST and creates reproducible train/validation splits
- Trains a multi-class softmax regression model in PyTorch
- Compares multiple learning rates and batch sizes
- Saves plots for best validation loss and training curves
- Includes automated tests for core model and training behavior

## Stack

- Python
- PyTorch
- Torchvision
- Matplotlib
- NumPy
- Pytest

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Train the model, run the experiments, and generate plots:

```bash
python main.py
```

Run the test suite:

```bash
pytest -q
```

## What I learned

- How to implement a multiclass classification pipeline in PyTorch
- How to use `CrossEntropyLoss` correctly with raw logits
- How batch size and learning rate affect optimization behavior
- How to structure a small ML project for repeatable experiments
- How to validate model and training code with focused tests

## Project Structure

```text
softmax-regression-assignment/
├── main.py
├── requirements.txt
├── src/
└── tests/
```
