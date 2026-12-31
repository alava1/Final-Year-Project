import argparse
import csv
import os
import statistics


RESULTS_FILE = "results/experiment_results.csv"


def load_results(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Results file not found: {file_path}. Run the training script first."
        )
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def analyse_results(rows):
    test_rows = [
        row for row in rows
        if row.get("record_type") == "test" and row.get("test_accuracy") not in ("", None)
    ]
    if not test_rows:
        raise ValueError("No final held-out test records found in the results file.")

    print("\nHELD-OUT TEST PERFORMANCE")
    print("=" * 58)
    grouped = {}
    for row in test_rows:
        grouped.setdefault(row["condition"], []).append(float(row["test_accuracy"]))

    for condition in ("Structured", "Random"):
        values = grouped.get(condition, [])
        if not values:
            print(f"{condition}: no test records")
            continue
        mean = statistics.mean(values)
        spread = statistics.stdev(values) if len(values) > 1 else 0.0
        print(
            f"{condition}: {mean:.2f}% mean accuracy "
            f"(SD {spread:.2f}, n={len(values)})"
        )
        for row in sorted(
            [r for r in test_rows if r["condition"] == condition],
            key=lambda item: int(item["seed"])
        ):
            print(
                f"  seed {row['seed']}: {float(row['test_accuracy']):.2f}% "
                f"(selected epoch {row['selected_epoch']})"
            )

    paired = {}
    for row in test_rows:
        paired.setdefault(int(row["seed"]), {})[row["condition"]] = float(row["test_accuracy"])
    differences = [
        values["Structured"] - values["Random"]
        for values in paired.values()
        if "Structured" in values and "Random" in values
    ]
    if differences:
        mean_difference = statistics.mean(differences)
        spread = statistics.stdev(differences) if len(differences) > 1 else 0.0
        print("\nPaired difference (Structured - Random): "
              f"{mean_difference:+.2f} percentage points (SD {spread:.2f})")
    print("\nInterpret differences cautiously; report the number of seeds and variability.")


def main():
    parser = argparse.ArgumentParser(description="Summarise final experimental test results.")
    parser.add_argument("--input", default=RESULTS_FILE)
    args = parser.parse_args()
    analyse_results(load_results(args.input))


if __name__ == "__main__":
    main()
