import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

from src.dataset import (
    load_cifar10,
    create_structured_order,
    create_random_order
)

from src.model import ObjectRecognitionCNN


def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


def evaluate_model(model, loader, criterion, device):
    """Evaluate the model using the test dataset."""

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


def run_experiment(
    condition,
    train_dataset,
    test_loader,
    order,
    epochs,
    batch_size,
    seed,
    device
):

    print(f"\nStarting {condition} experiment")

    # Use identical initial model weights for both conditions.
    set_seed(seed)

    model = ObjectRecognitionCNN(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    train_subset = torch.utils.data.Subset(
        train_dataset,
        order
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=False
    )

    history = []

    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        test_loss, test_accuracy = evaluate_model(
            model,
            test_loader,
            criterion,
            device
        )

        result = {
            "condition": condition,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy
        }

        history.append(result)

        print(
            f"{condition} | "
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Accuracy: {train_accuracy:.2f}% | "
            f"Test Accuracy: {test_accuracy:.2f}%"
        )

    return history


def save_results(results, output_path):

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True
    )

    fieldnames = [
        "condition",
        "epoch",
        "train_loss",
        "train_accuracy",
        "test_loss",
        "test_accuracy"
    ]

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_path}")


def main():

    parser = argparse.ArgumentParser(
        description="Compare structured and random visual learning sequences."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    train_dataset, test_dataset = load_cifar10()

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    structured_order = create_structured_order(
        train_dataset
    )

    random_order = create_random_order(
        train_dataset,
        seed=args.seed
    )

    structured_results = run_experiment(
        condition="Structured",
        train_dataset=train_dataset,
        test_loader=test_loader,
        order=structured_order,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device
    )

    random_results = run_experiment(
        condition="Random",
        train_dataset=train_dataset,
        test_loader=test_loader,
        order=random_order,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device
    )

    all_results = structured_results + random_results

    save_results(
        all_results,
        "results/experiment_results.csv"
    )

    print("\nBoth experiments completed.")


if __name__ == "__main__":
    main()
