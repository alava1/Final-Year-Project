import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


def load_cifar10(data_dir="./data"):
    """
    Download and load the CIFAR-10 dataset.
    """

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    return train_dataset, test_dataset


def create_structured_order(dataset):
    """
    Arrange training samples by their class labels.
    """

    labels = np.array(dataset.targets)
    indices = np.argsort(labels, kind="stable")

    return indices.tolist()


def create_random_order(dataset, seed=42):
    """
    Randomly shuffle training sample indices.
    """

    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)

    return indices.tolist()


def create_data_loader(dataset, batch_size=128, order=None):

    if order is not None:
        dataset = Subset(dataset, order)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )
