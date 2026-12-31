# Experimental results

This directory is the destination for locally generated experiment outputs.

After running the training script, the following files are created:

| File | Contents |
|---|---|
| `experiment_results.csv` | Epoch-level train/validation records and final held-out test records by condition and seed |
| `validation_accuracy_comparison.png` | Mean validation accuracy by epoch, with across-seed variability |
| `test_accuracy_comparison.png` | Final held-out test accuracy by condition, summarised across seeds |

No performance values are supplied in advance. Only report findings from completed, reproducible runs. Generated CSV and image files are excluded from version control by `.gitignore`.
