# Learning Object Recognition from Infant-Like Viewing Sequences

## 1. Project Overview

This project investigates how the order in which visual information is presented influences the ability of a machine-learning model to recognize objects.

Inspired by the importance of early visual experiences in human development, the study explores whether presenting images in structured sequences, rather than completely random sequences, can influence the learning process and recognition performance of artificial neural networks.

The project uses deep learning and computer vision techniques to compare different image presentation strategies and examine their effects on object classification.

**Note:** The project uses infant-like viewing sequences as a computational research inspiration. It does not attempt to reproduce or fully explain human infant cognition.

## 2. Research Problem

Traditional image classification models are commonly trained using shuffled datasets. However, the influence of image presentation order on the development of object recognition capabilities remains an interesting area for computational investigation.

This research explores whether structured visual exposure can produce differences in model learning behaviour compared with randomly ordered visual exposure.

## 3. Aim and Objectives

### Aim

To investigate the influence of infant-like visual exposure sequences on object recognition performance using deep learning.

### Objectives

1. Develop a deep-learning model for image classification.
2. Implement structured and randomly shuffled image presentation strategies.
3. Train models under different visual exposure conditions.
4. Evaluate and compare their classification performance.
5. Analyse training behaviour and recognition accuracy.
6. Visualise experimental results to identify differences between the learning conditions.

## 4. Research Methodology

The project follows an experimental machine-learning approach.

Two image presentation conditions will be investigated:

- **Structured Presentation:** Images are presented in organised class-based sequences.
- **Random Presentation:** Images are presented in a randomly shuffled sequence.

A convolutional neural network (CNN) will be used to learn visual features and classify objects.

The experimental conditions will be evaluated using consistent datasets, model configurations, and training settings to support a fair comparison.

## 5. Technologies and Tools

- Python
- PyTorch
- Convolutional Neural Networks (CNN)
- Computer Vision
- NumPy
- Matplotlib
- CIFAR-10 Dataset

## 6. Dataset

The initial implementation uses the CIFAR-10 dataset, which contains labelled images across ten object categories.

The dataset provides a standard benchmark for investigating image classification and comparing model performance under different training conditions.

## 7. Project Structure

```text
infant-like-object-recognition/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualization.py
│
├── notebooks/
│
├── results/
│
└── docs/
    └── methodology.md
