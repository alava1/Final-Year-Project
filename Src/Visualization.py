import os
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_FILE = "results/experiment_results.csv"
OUTPUT_DIR = "results"


def load_results():
    """Load experimental results."""

    if not os.path.exists(RESULTS_FILE):
        raise FileNotFoundError(
            "Experiment results not found. "
            "Run src.train before generating graphs."
        )

    return pd.read_csv(RESULTS_FILE)


def plot_accuracy(results):
    """Plot test accuracy across training epochs."""

    plt.figure(figsize=(10, 6))

    for condition in ["Structured", "Random"]:

        data = results[
            results["condition"] == condition
        ]

        plt.plot(
            data["epoch"],
            data["test_accuracy"],
            marker="o",
            label=f"{condition} Presentation"
        )

    plt.title("Object Recognition Accuracy Comparison")
    plt.xlabel("Training Epoch")
    plt.ylabel("Test Accuracy (%)")

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "accuracy_comparison.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Accuracy graph saved: {output_path}")


def plot_loss(results):
    """Plot test loss across training epochs."""

    plt.figure(figsize=(10, 6))

    for condition in ["Structured", "Random"]:

        data = results[
            results["condition"] == condition
        ]

        plt.plot(
            data["epoch"],
            data["test_loss"],
            marker="o",
            label=f"{condition} Presentation"
        )

    plt.title("Object Recognition Loss Comparison")
    plt.xlabel("Training Epoch")
    plt.ylabel("Test Loss")

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "loss_comparison.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Loss graph saved: {output_path}")


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating experimental visualisations...")

    results = load_results()

    plot_accuracy(results)
    plot_loss(results)

    print("\nVisualisation completed successfully.")


if __name__ == "__main__":
    main()
