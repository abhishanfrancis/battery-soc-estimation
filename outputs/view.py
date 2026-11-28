"""Build a browsable Markdown index and learning curves from saved model runs."""
# Last edited: 2026-11-29 02:26 IST (UTC+05:30)

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

# Render plots to files so this command can run without a graphical session.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS = Path(__file__).resolve().parent


def read_json(path):
    """Read a run or metrics file when it exists."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def plot_history(directory, best_epoch):
    """Plot training and validation MAE in SoC percentage points."""
    # Skip a curve if the run has no compatible history.
    path = directory / "history.csv"
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"epoch", "mae", "val_mae"}.issubset(rows[0]):
        return

    epochs = [int(row["epoch"]) for row in rows]
    figure, axis = plt.subplots(figsize=(8, 4.3), layout="constrained")
    # Use the same percentage-point units as the scores in the run summary.
    for column, label in (("mae", "Training"), ("val_mae", "Validation")):
        axis.plot(epochs, [100 * float(row[column]) for row in rows], marker="o", markersize=3, label=label)
    # Mark the epoch whose weights were saved for evaluation.
    axis.axvline(best_epoch, color="0.45", linestyle="--", label="Saved checkpoint")
    axis.set(xlabel="Epoch", ylabel="MAE (SoC percentage points)", title="Training and validation error")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(directory / "learning_curves.png", dpi=140)
    plt.close(figure)


def score_table(scores):
    """Show pooled, per-source, and chamber-temperature scoring in one table."""
    # List the pooled score first, then each battery and temperature group.
    groups = [("All windows", scores["pooled"])]
    groups.extend((source.upper() if source == "lg" else source.title(), score)
                  for source, score in scores["by_source_dataset"].items())
    temperatures = scores.get("by_ambient_c", {})
    groups.extend((f"{temperature} °C", temperatures[temperature])
                  for temperature in sorted(temperatures, key=float))
    table = ["| Group | Windows | MAE (pp) | RMSE (pp) |", "| --- | ---: | ---: | ---: |"]
    for name, score in groups:
        table.append(f"| {name} | {score['windows']:,} | {score['mae_pp']:.3f} | {score['rmse_pp']:.3f} |")
    return table


def write_summary(directory, run, validation, test):
    """Write a run page linking to the checkpoint, scaler, and detailed scores."""
    # Keep the files needed to reuse the model visible on its summary page.
    model_path = f"{run['model'].lower()}.keras"
    lines = [f"# {run['model']} · {directory.name}", "",
             f"Dataset `{run['dataset']}` · Checkpoint epoch {run['best_epoch']}", "",
             f"Inputs in order: `{', '.join(run['features'])}`", "",
             f"[Saved model]({model_path}) · [Scaler](scaler.joblib) · [Run settings](run.json) · [Epoch history](history.csv)"]
    # Include the curve and score sections only once their files exist.
    if (directory / "learning_curves.png").is_file():
        lines.extend(["", "![Training and validation MAE by epoch](learning_curves.png)"])
    for split, scores in (("Validation", validation), ("Test", test)):
        if scores:
            lines.extend(["", f"## {split}", "", *score_table(scores), "",
                          f"[Full metrics]({split.lower()}_metrics.json)"])
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Discover completed runs and refresh their index and individual summaries."""
    # Identify the current split by its file contents even when a run has a custom name.
    current_file = OUTPUTS.parent / "data" / "processed_data" / "combined" / "measurements.csv.gz"
    current_hash = None
    if current_file.is_file():
        with current_file.open("rb") as stream:
            current_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    lines = ["# Saved Model Runs", "", "[Output guide](README.md)", "",
             "MAE and RMSE are shown in SoC percentage points. An em dash means the split has not been scored.", "",
             "| Model | Data split | Run | Validation MAE | Test MAE | Test RMSE |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    # Build the index from saved checkpoints and skip work that is still being written.
    for path in sorted((OUTPUTS / "runs").rglob("run.json"), reverse=True):
        if any(part.startswith(".run-") for part in path.relative_to(OUTPUTS).parts):
            continue
        directory = path.parent
        run = read_json(path)
        if not (directory / f"{run['model'].lower()}.keras").is_file():
            continue
        validation = read_json(directory / "validation_metrics.json")
        test = read_json(directory / "test_metrics.json")
        plot_history(directory, run["best_epoch"])
        write_summary(directory, run, validation, test)
        link = (directory / "summary.md").relative_to(OUTPUTS).as_posix()
        # Keep older experiment assignments visibly separate from seed-42 results.
        split = run["dataset"]
        if split == "combined":
            split = "Random 42" if current_hash and run.get("data_sha256") == current_hash else "Combined"
            if "data_sha256" not in run:
                split = "Original benchmark"
        validation_mae = f"{validation['pooled']['mae_pp']:.3f}" if validation else "—"
        test_mae = f"{test['pooled']['mae_pp']:.3f}" if test else "—"
        test_rmse = f"{test['pooled']['rmse_pp']:.3f}" if test else "—"
        lines.append(f"| {run['model']} | {split} | [{directory.name}]({link}) | {validation_mae} | {test_mae} | {test_rmse} |")
    # Write one entry page with links to all the individual run summaries.
    path = OUTPUTS / "INDEX.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Open {path}")


if __name__ == "__main__":
    main()
