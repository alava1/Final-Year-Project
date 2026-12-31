# Learning Object Recognition from Infant-Like Viewing Sequences

## Project overview

This project investigates whether the order in which labelled images are presented during model training influences a convolutional neural network's object-recognition performance.

It compares two training sequences on CIFAR-10:

- **Structured:** training images are grouped by class label.
- **Random:** the same training images are presented in a seeded random order.

The phrase *infant-like* describes the research inspiration only. This computational experiment does not reproduce infant cognition or support claims about how human infants learn.

## Research objectives

1. Build a CNN image classifier using PyTorch.
2. Compare class-grouped and randomly ordered training sequences.
3. Keep the data split, preprocessing and training settings consistent.
4. Repeat paired experiments across multiple random seeds.
5. Select checkpoints using validation data and evaluate on a held-out test set.
6. Analyse learning curves and final performance without assuming an outcome.

## Dataset

The baseline uses CIFAR-10 (50,000 training images and 10,000 test images across ten classes). The training partition is split once, stratified by class, into 90% training and 10% validation. The test partition is not used for checkpoint selection.

The dataset downloads automatically through torchvision when training starts. Dataset files are stored under `data/` and are excluded from Git.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── docs/
│   └── methodology.md
├── results/
│   └── README.md
└── src/
    ├── __init__.py
    ├── dataset.py
    ├── model.py
    ├── train.py
    ├── evaluate.py
    └── visualization.py
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the experiment

Run from the repository root:

```bash
python -m src.train --epochs 10 --batch-size 128 --seeds 42 43 44 45 46
```

Optional arguments:

- `--epochs`: number of training epochs per condition and seed (default: 10).
- `--batch-size`: mini-batch size (default: 128).
- `--seeds`: one or more paired random seeds (default: 42–46).
- `--output`: CSV output path (default: `results/experiment_results.csv`).

Summarise final held-out test results:

```bash
python -m src.evaluate
```

Generate validation and test comparison figures:

```bash
python -m src.visualization
```

## Outputs

The training script writes `results/experiment_results.csv`. It contains epoch-level training/validation records and separate final test records for each condition and seed. Visualisation creates:

- `results/validation_accuracy_comparison.png`
- `results/test_accuracy_comparison.png`

These outputs are generated locally and are not committed automatically.

## Methodological safeguards

- One fixed, stratified training/validation split is shared by all runs.
- The held-out test set is evaluated only after validation-based checkpoint selection.
- Each seed pairs initial model weights across the two conditions.
- Results are repeated across seeds and summarised with mean and standard deviation.
- Group Normalisation avoids BatchNorm running statistics being directly determined by class composition within each batch.
- Class-grouped ordering still changes the temporal sequence of gradient updates; this limitation is discussed in `docs/methodology.md`.

## Research integrity

No results are included until experiments have actually run. Do not report expected, estimated or fabricated accuracy values as findings.
