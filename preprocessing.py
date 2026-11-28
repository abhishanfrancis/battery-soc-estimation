"""Combine LG and Panasonic measurements and split whole experiments."""
# Last edited: 2026-11-29 02:26 IST (UTC+05:30)

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Resolve the project paths relative to this file so the command can run from another directory.
ROOT = Path(__file__).resolve().parent
FEATURES = ["voltage_v", "current_a", "temperature_c"]
TIME = "time_s"
TARGET = "reference_soc"
PROCESSED_DATA = ROOT / "data" / "processed_data"
COMBINED_PATH = PROCESSED_DATA / "combined" / "measurements.csv.gz"
SPLITS = ("train", "validation", "test")
RANDOM_STATE = 42
# Use a consistent schema for both battery datasets and the combined file.
MEASUREMENT_COLUMNS = [TIME, *FEATURES, TARGET, "segment_id", "experiment_id", "split"]
COMBINED_COLUMNS = [
    "source_dataset", "experiment_id", "segment_id", TIME, *FEATURES,
    "ambient_c", "nominal_capacity_ah", TARGET, "split",
]


def load_source(directory: Path, source_dataset: str, capacity_ah: float) -> pd.DataFrame:
    """Read one source and add its chamber setpoints and recording identifiers."""
    # Read only the columns needed for the combined file and preserve numeric precision.
    measurements = pd.read_csv(
        directory / "measurements.csv.gz", usecols=MEASUREMENT_COLUMNS, float_precision="round_trip"
    )
    # Use only experiments that passed the source pipeline’s acceptance checks.
    manifest = pd.read_csv(directory / "experiments.csv")
    included = manifest.loc[manifest["status"].eq("included"), ["experiment_id", "ambient_c", "split"]]
    if manifest["experiment_id"].isna().any() or measurements["experiment_id"].isna().any():
        raise ValueError(f"{source_dataset}: missing experiment ID.")
    if not manifest["experiment_id"].is_unique:
        raise ValueError(f"{source_dataset}: duplicate experiment IDs in the manifest.")
    if set(measurements["experiment_id"]) != set(included["experiment_id"]):
        raise ValueError(f"{source_dataset}: measurements must match the included manifest experiments.")

    # The left join keeps the original measurement order within each recording.
    measurements = measurements.merge(
        included.rename(columns={"split": "manifest_split"}),
        on="experiment_id", how="left", sort=False, validate="many_to_one",
    )
    # Check the source assignments before using or replacing them.
    if not measurements["split"].eq(measurements["manifest_split"]).all():
        raise ValueError(f"{source_dataset}: measurement splits must match the manifest.")
    if set(measurements["split"]) != set(SPLITS):
        raise ValueError(f"{source_dataset}: expected train, validation, and test splits.")

    # Check the values used to build windows and keep the SoC target in its expected range.
    numeric_columns = [TIME, *FEATURES, TARGET, "segment_id", "ambient_c"]
    if not np.isfinite(measurements[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{source_dataset}: found missing or non-finite measurements or metadata.")
    if not measurements[TARGET].between(0, 1).all():
        raise ValueError(f"{source_dataset}: reference SoC must be between 0 and 1.")

    # Keep the source label and prefix recording IDs to avoid name collisions across batteries.
    measurements["source_dataset"] = source_dataset
    measurements["experiment_id"] = source_dataset + ":" + measurements["experiment_id"]
    measurements["nominal_capacity_ah"] = capacity_ah
    return measurements[COMBINED_COLUMNS]


def assign_splits(measurements):
    """Randomly assign whole experiments within each source using seed 42."""
    assignments = {}
    # Split each source separately so all three splits contain both batteries.
    for _, source in measurements.groupby("source_dataset"):
        # Sort unique experiment IDs first so the seed gives the same assignments if row order changes.
        experiments = sorted(source["experiment_id"].unique())
        train, held_out = train_test_split(experiments, test_size=0.30, random_state=RANDOM_STATE)
        validation, test = train_test_split(held_out, test_size=0.50, random_state=RANDOM_STATE)
        # Assign splits to experiment IDs first, then use that mapping for every row.
        for split, experiment_ids in zip(SPLITS, (train, validation, test)):
            assignments.update({experiment_id: split for experiment_id in experiment_ids})
    return measurements["experiment_id"].map(assignments)


def main():
    """Write pooled measurements with random or historical experiment assignments."""
    # Default to seed 42 and allow rebuilding the historical benchmark input.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("random42", "original"), default="random42")
    args = parser.parse_args()
    # Take one measurement table per battery and retain its nominal capacity.
    lg = load_source(PROCESSED_DATA / "lg", "lg", 3.0)
    panasonic = load_source(PROCESSED_DATA / "panasonic" / "lstm", "panasonic", 2.9)
    combined = pd.concat([lg, panasonic], ignore_index=True)
    # Give historical data a separate destination so it cannot replace the current split.
    destination = COMBINED_PATH
    if args.split == "random42":
        combined["split"] = assign_splits(combined)
    else:
        destination = COMBINED_PATH.parent / "original" / COMBINED_PATH.name

    # A recording and all its segments must stay together in one split.
    if not combined.groupby("experiment_id")["split"].nunique().eq(1).all():
        raise ValueError("An experiment appears in multiple splits.")

    # Write a temporary file first so training never reads a partially written CSV.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary_file = Path(directory) / destination.name
        combined.to_csv(temporary_file, index=False, compression={"method": "gzip", "mtime": 0})
        temporary_file.replace(destination)

    # Report row totals as well as the path so users can check the generated file.
    counts = combined.groupby("split").size()
    print(f"Wrote {len(combined):,} readings to {destination}")
    for split in SPLITS:
        print(f"{split}: {counts[split]:,} readings")


if __name__ == "__main__":
    main()
