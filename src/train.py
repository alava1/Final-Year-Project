import argparse
import csv
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from src.dataset import load_cifar10, create_random_order
from src.model import ObjectRecognitionCNN


RESULTS_PATH = "results/experiment_results.csv"
VALIDATION_FRACTION = 0.10
SPLIT_SEED = 2025


def set_seed(seed):
    """Set Python, NumPy and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stratified_train_validation_indices(dataset, validation_fraction=0.10, seed=2025):
    """Create one reproducible, class-stratified train/validation split."""
    labels = np.asarray(dataset.targets)
    rng = np.random.default_rng(seed)
    train_indices, validation_indices = [], []

    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        rng.shuffle(class_indices)
        validation_count = max(1, int(round(len(class_indices) * validation_fraction)))
        validation_indices.extend(class_indices[:validation_count].tolist())
        train_indices.extend(class_indices[validation_count:].tolist())

    return sorted(train_indices), sorted(validation_indices)


def make_loader(dataset, indices, batch_size, device, order=None):
    selected = indices if order is None else [indices[i] for i in order]
    subset = Subset(dataset, selected)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_count = labels.size(0)
            total_loss += loss.item() * batch_count
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_count

    return total_loss / total, 100.0 * correct / total


def run_condition(condition, train_dataset, train_indices, validation_loader,
                  test_loader, order, epochs, batch_size, seed, device):
    """Train one condition; choose checkpoint on validation data; test once."""
    print(f"\nSeed {seed}: {condition} presentation")

    # Resetting the seed before construction pairs initial weights across conditions.
    set_seed(seed)
    model = ObjectRecognitionCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_loader = make_loader(
        train_dataset, train_indices, batch_size, device, order=order
    )

    history = []
    best_validation_accuracy = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, criterion, device
        )

        history.append({
            "record_type": "epoch",
            "condition": condition,
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "test_loss": "",
            "test_accuracy": "",
            "selected_epoch": "",
        })

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train acc {train_accuracy:.2f}% | "
            f"validation acc {validation_accuracy:.2f}%"
        )

    # The held-out test set is not used for epoch-by-epoch model selection.
    model.load_state_dict(best_state)
    test_loss, test_accuracy = run_epoch(
        model, test_loader, criterion, device
    )
    history.append({
        "record_type": "test",
        "condition": condition,
        "seed": seed,
        "epoch": best_epoch,
        "train_loss": "",
        "train_accuracy": "",
        "validation_loss": "",
        "validation_accuracy": best_validation_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "selected_epoch": best_epoch,
    })

    print(
        f"Selected epoch {best_epoch} | "
        f"held-out test accuracy {test_accuracy:.2f}%"
    )
    return history


def save_results(rows, output_path):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = [
        "record_type", "condition", "seed", "epoch",
        "train_loss", "train_accuracy",
        "validation_loss", "validation_accuracy",
        "test_loss", "test_accuracy", "selected_epoch",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nExperiment records saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare structured and random CIFAR-10 presentation sequences."
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--output", default=RESULTS_PATH)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers.")
    if not args.seeds:
        parser.error("Provide at least one random seed.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Paired experiment seeds: {args.seeds}")

    # Data acquisition and split are common to every condition and seed.
    set_seed(SPLIT_SEED)
    train_dataset, test_dataset = load_cifar10()
    train_indices, validation_indices = stratified_train_validation_indices(
        train_dataset, VALIDATION_FRACTION, SPLIT_SEED
    )
    validation_loader = DataLoader(
        Subset(train_dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Ordering is defined over the training partition only.
    training_view = Subset(train_dataset, train_indices)
    training_labels = np.asarray(train_dataset.targets)[train_indices]
    structured_order = np.argsort(training_labels, kind="stable").tolist()
    all_rows = []

    for seed in args.seeds:
        random_order = create_random_order(training_view, seed=seed)

        all_rows.extend(run_condition(
            "Structured", train_dataset, train_indices,
            validation_loader, test_loader, structured_order,
            args.epochs, args.batch_size, seed, device
        ))
        all_rows.extend(run_condition(
            "Random", train_dataset, train_indices,
            validation_loader, test_loader, random_order,
            args.epochs, args.batch_size, seed, device
        ))

    save_results(all_rows, args.output)
    print("\nAll requested condition/seed runs have finished.")


if __name__ == "__main__":
    main()
