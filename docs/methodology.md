# Research Methodology

## 1. Introduction

This study investigates how the order of visual information presentation influences object recognition performance in artificial neural networks.

The research draws inspiration from early visual learning experiences and explores whether structured exposure to visual information produces different learning outcomes from randomly ordered exposure.

The investigation is conducted computationally using a convolutional neural network (CNN).

## 2. Research Design

The study adopts an experimental comparative research design.

Two experimental conditions are established:

### 2.1 Structured Visual Presentation

Images are arranged according to their respective object categories before being presented to the neural network.

This creates organised sequences in which images belonging to the same category appear together.

### 2.2 Random Visual Presentation

Images are shuffled using a random ordering procedure before being presented to the neural network.

This condition provides a comparison against structured visual exposure.

## 3. Dataset

The CIFAR-10 dataset is used for the initial experiments.

It contains 60,000 colour images distributed across ten object categories.

The dataset consists of:

- 50,000 training images.
- 10,000 testing images.
- 10 object categories.
- Image dimensions of 32 × 32 pixels.

The same dataset is used for both experimental conditions.

## 4. Model Architecture

A Convolutional Neural Network (CNN) is implemented using PyTorch.

The architecture consists of:

- Convolutional layers for visual feature extraction.
- Batch normalisation for training stability.
- ReLU activation functions.
- Max-pooling layers for spatial dimension reduction.
- Fully connected layers for classification.
- Dropout for regularisation.

The network produces predictions across the ten CIFAR-10 object categories.

## 5. Experimental Procedure

The experiment follows these stages:

1. Download and prepare the CIFAR-10 dataset.
2. Apply image preprocessing and normalisation.
3. Generate structured and random image sequences.
4. Initialise the CNN using controlled random seeds.
5. Train the model under the structured presentation condition.
6. Train the model under the random presentation condition.
7. Evaluate both models using the same test dataset.
8. Record training and testing metrics.
9. Generate comparative visualisations.

## 6. Experimental Variables

### Independent Variable

The image presentation strategy:

- Structured presentation.
- Random presentation.

### Dependent Variables

- Training accuracy.
- Testing accuracy.
- Training loss.
- Testing loss.
- Learning behaviour across training epochs.

### Controlled Variables

To improve experimental comparability, the following should remain consistent:

- Dataset.
- CNN architecture.
- Number of training epochs.
- Batch size.
- Optimisation algorithm.
- Learning rate.
- Initial model weights.
- Data preprocessing.
- Testing dataset.

## 7. Evaluation Metrics

### Classification Accuracy

Measures the percentage of correctly classified images.

Accuracy = (Correct Predictions / Total Predictions) × 100

### Cross-Entropy Loss

Measures the difference between the model's predicted probability distribution and the actual class labels.

Lower loss generally indicates better predictive performance.

## 8. Experimental Reproducibility

Random seeds are used to support reproducibility.

However, a single training run is insufficient to establish a reliable conclusion.

Future experimental runs should use multiple random seeds and report average performance and variability.

## 9. Research Limitations

The study has several limitations:

- CIFAR-10 contains small, labelled images and does not represent the full complexity of natural visual experiences.
- Class-based image ordering is a simplified representation of structured visual exposure.
- The CNN architecture does not reproduce the biological mechanisms of infant visual development.
- Results from artificial neural networks cannot automatically be generalised to human infants.

## 10. Expected Research Contribution

The study aims to provide experimental insight into how the organisation of visual training data may influence artificial object recognition.

It may contribute to further investigations into learning sequences, data presentation strategies, and the development of machine-learning systems.
