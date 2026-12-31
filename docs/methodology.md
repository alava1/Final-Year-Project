# Research Methodology

## 1. Research Design

This study uses a controlled computational experiment to examine whether the order of image presentation during supervised training affects the object-recognition performance of a convolutional neural network. The term *infant-like* describes the inspiration for comparing organised and less organised exposure sequences. The experiment is not a model of infant cognition and cannot establish how human infants learn.

## 2. Dataset

The experiment uses CIFAR-10: 60,000 labelled colour images (50,000 training and 10,000 test images), across ten classes, at 32 × 32 pixels. The training partition is divided once into a class-stratified 90% training subset and 10% validation subset using a fixed split seed (2025). The official 10,000-image test partition remains held out until checkpoint selection is complete.

The same split, preprocessing and test examples are used for both conditions and all repeated seeds. Images are converted to tensors and normalised using the established CIFAR-10 channel statistics. No augmentation is applied in this baseline experiment.

## 3. Experimental Conditions

### 3.1 Structured presentation

Training examples are ordered by class label, producing class-grouped sequences. The ordering is applied only to the training partition. Validation and test examples are not reordered.

### 3.2 Random presentation

The same training examples are permuted using a seeded random permutation. A distinct reproducible permutation is generated for each experimental seed.

The conditions differ in the sequence in which the training examples are encountered. Because class-grouped ordering also creates class-homogeneous mini-batches, the experiment tests this particular ordering/batch-composition treatment; it does not isolate every possible meaning of structured visual exposure.

## 4. Model

A convolutional neural network is implemented in PyTorch. It contains three convolutional blocks with 32, 64 and 128 channels, Group Normalisation, ReLU activation and max pooling, followed by fully connected classification layers and dropout. Group Normalisation is used instead of Batch Normalisation to avoid batch-level running statistics being directly influenced by the class composition of each mini-batch.

The same architecture and optimiser settings are used in both conditions. The loss function is cross-entropy and the optimiser is Adam with learning rate 0.001.

## 5. Controls and Repeated Runs

For each seed, model initialisation is reset before each condition is constructed, pairing the initial model weights across structured and random runs. Five seeds are used by default (42–46). The training/validation split is fixed independently of these model/order seeds.

The following are held constant: dataset split, model architecture, initial weights within each paired seed, preprocessing, batch size, number of epochs, loss function, optimiser and learning rate. Training examples are processed without additional shuffling after the condition-specific ordering has been created. The same condition-specific sequence is repeated each epoch.

## 6. Model Selection and Evaluation

Training loss and accuracy are recorded each epoch. Validation loss and accuracy are calculated each epoch and validation accuracy is used to select the checkpoint. The held-out test set is evaluated only once per condition and seed, after selecting the checkpoint. Test metrics are not used for model selection.

Primary outcome: final held-out test accuracy. Secondary outcomes: validation accuracy/loss trajectories and final test loss. Results are reported per seed and summarised using the mean and standard deviation. The paired difference between conditions is also calculated for seeds shared by both conditions.

## 7. Variables

**Independent variable:** training-image presentation order (class-grouped or seeded random).

**Dependent variables:** training and validation loss/accuracy by epoch, selected epoch, and final held-out test loss/accuracy.

**Controlled variables:** data split, model architecture, paired initialisation, preprocessing, batch size, epochs, optimiser, learning rate and evaluation procedure.

## 8. Reproducibility

Python, NumPy and PyTorch random generators are seeded. cuDNN deterministic settings are enabled where available. Hardware and library versions should be recorded when reporting results. Deterministic execution can still vary across hardware and software environments.

Example command:

```bash
python -m src.train --epochs 10 --batch-size 128 --seeds 42 43 44 45 46
python -m src.evaluate
python -m src.visualization
```

## 9. Limitations and Interpretation

CIFAR-10 is a small-image benchmark and does not represent the complexity, continuity or multimodal nature of natural infant visual experience. Class-grouped presentation is a simplified and strongly class-segregated sequence. Even with Group Normalisation, order can affect optimisation dynamics and the temporal distribution of gradient updates. Findings therefore concern this model, dataset, training setup and ordering manipulation only.

The experiment is not evidence about biological development, infant perception or human learning. A future extension could compare additional schedules (for example, gradual class mixing) and include controls that separate sequence order from mini-batch class composition.

## 10. Research Integrity

No performance values or conclusions are assumed in advance. Report only metrics generated by completed runs. If runs fail or are incomplete, document that fact rather than filling missing values or presenting expected results as findings.
