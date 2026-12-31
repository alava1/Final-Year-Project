import os
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_FILE = "results/experiment_results.csv"
OUTPUT_DIR = "results"


def load_results(path=RESULTS_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Results file not found: {path}. Run the training script first."
        )
    return pd.read_csv(path)


def plot_validation_curves(results):
    """Plot mean validation accuracy by epoch across repeated seeds."""
    epoch_rows = results[results["record_type"] == "epoch"].copy()
    if epoch_rows.empty:
        raise ValueError("No epoch-level validation records are available.")

    plt.figure(figsize=(10, 6))
    for condition in ("Structured", "Random"):
        subset = epoch_rows[epoch_rows["condition"] == condition]
        summary = subset.groupby("epoch")["validation_accuracy"].agg(["mean", "std"])
        plt.plot(summary.index, summary["mean"], marker="o", label=condition)
        if summary["std"].notna().any():
            lower = (summary["mean"] - summary["std"]).clip(lower=0)
            upper = (summary["mean"] + summary["std"]).clip(upper=100)
            plt.fill_between(summary.index, lower, upper, alpha=0.15)

    plt.title("Validation Accuracy Across Training Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "validation_accuracy_comparison.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved {path}")


def plot_test_accuracy(results):
    """Plot final held-out test accuracy by condition across seeds."""
    test_rows = results[
        (results["record_type"] == "test") & results["test_accuracy"].notna()
    ].copy()
    if test_rows.empty:
        raise ValueError("No final test records are available.")

    conditions = ["Structured", "Random"]
    means = [test_rows.loc[test_rows.condition == c, "test_accuracy"].mean() for c in conditions]
    stds = [
        test_rows.loc[test_rows.condition == c, "test_accuracy"].std(ddof=1)
        for c in conditions
    ]
    stds = [0.0 if pd.isna(value) else value for value in stds]

    plt.figure(figsize=(8, 6))
    plt.bar(conditions, means, yerr=stds, capsize=5)
    plt.title("Final Held-Out Test Accuracy Across Seeds")
    plt.ylabel("Test Accuracy (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "test_accuracy_comparison.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = load_results()
    plot_validation_curves(results)
    plot_test_accuracy(results)


if __name__ == "__main__":
    main()
