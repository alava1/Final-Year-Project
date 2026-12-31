import csv
import os
import sys


RESULTS_FILE = "results/experiment_results.csv"


def load_results(file_path):
    """Load experimental results from CSV."""

    if not os.path.exists(file_path):
        print("Error: Experimental results not found.")
        print("Run src.train before evaluating the results.")
        sys.exit(1)

    with open(file_path, "r", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)


def analyse_results(results):
    """Compare structured and random learning conditions."""

    conditions = ["Structured", "Random"]

    for condition in conditions:

        condition_results = [
            row for row in results
            if row["condition"] == condition
        ]

        if not condition_results:
            print(f"No results found for {condition}.")
            continue

        final_result = max(
            condition_results,
            key=lambda row: int(row["epoch"])
        )

        best_result = max(
            condition_results,
            key=lambda row: float(row["test_accuracy"])
        )

        print(f"\n{condition.upper()} LEARNING")
        print("-" * 40)

        print(
            "Final Test Accuracy: "
            f"{float(final_result['test_accuracy']):.2f}%"
        )

        print(
            "Final Test Loss: "
            f"{float(final_result['test_loss']):.4f}"
        )

        print(
            "Best Test Accuracy: "
            f"{float(best_result['test_accuracy']):.2f}%"
        )

        print(
            "Best Accuracy Epoch: "
            f"{best_result['epoch']}"
        )


def main():

    print("OBJECT RECOGNITION EXPERIMENT ANALYSIS")
    print("=" * 45)

    results = load_results(RESULTS_FILE)

    analyse_results(results)


if __name__ == "__main__":
    main()
