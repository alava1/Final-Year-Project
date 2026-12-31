# Dataset Documentation

## 1. Dataset Overview

This project uses the CIFAR-10 dataset for object recognition experiments.

CIFAR-10 is a publicly available image classification dataset containing 60,000 colour images distributed across ten object categories.

## 2. Dataset Categories

The ten categories are:

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

## 3. Dataset Distribution

The dataset consists of:

| Dataset | Number of Images |
|---|---:|
| Training | 50,000 |
| Testing | 10,000 |
| Total | 60,000 |

Image dimensions: 32 × 32 pixels.

## 4. Dataset Acquisition

The dataset is downloaded automatically through the PyTorch torchvision library when the training script is executed.

No manual dataset upload is required.

## 5. Data Organisation

Downloaded dataset files are stored in this directory.

The raw dataset is excluded from Git tracking to avoid unnecessarily increasing repository size.

## 6. Research Application

The dataset supports two experimental image presentation conditions:

- Structured visual presentation.
- Random visual presentation.

Both conditions use the same CIFAR-10 training and testing datasets.

## 7. Source

CIFAR-10 dataset:

https://www.cs.toronto.edu/~kriz/cifar.html
