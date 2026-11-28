"""Evaluate a standalone LSTM state-of-charge model."""
# Last edited: 2026-11-29 02:26 IST (UTC+05:30)

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["voltage_v", "current_a", "temperature_c"]
TIME = "time_s"
TARGET = "reference_soc"
WINDOW = 60
GAP = 1.5
MODEL = "LSTM"
SPLIT = "validation"


def read_measurements(path, dataset, features, expected_hash=None):
    """Read measurements and verify that the saved run uses the same data file."""
    # Fingerprint the input so a saved model cannot silently be scored on a different split.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_hash and digest != expected_hash:
            raise ValueError("The measurements do not match the file used by this run.")
        stream.seek(0)
        compression = "gzip" if path.suffix == ".gz" else None
        rows = pd.read_csv(stream, compression=compression, float_precision="round_trip")
    # Older single-battery files need a source label for grouping and reporting.
    if dataset != "combined" and "source_dataset" not in rows:
        rows["source_dataset"] = dataset

    # Check the recording labels before building any windows to catch split leakage.
    fields = ["experiment_id", "segment_id", "source_dataset", "split"]
    if dataset == "combined":
        fields.append("ambient_c")
    if rows[fields].isna().any().any():
        raise ValueError("The measurements contain missing recording metadata.")
    if set(rows["split"]) != {"train", "validation", "test"}:
        raise ValueError("The file must contain train, validation, and test splits.")
    if not rows.groupby("experiment_id")["split"].nunique().eq(1).all():
        raise ValueError("An experiment appears in multiple splits.")
    # Require both batteries in every combined split so each battery contributes to the scores.
    expected_sources = {"lg", "panasonic"} if dataset == "combined" else {dataset}
    for split, group in rows.groupby("split"):
        if set(group["source_dataset"]) != expected_sources:
            raise ValueError(f"Unexpected sources in the {split} split.")

    # Divide current by nominal capacity when the chosen inputs use C-rate.
    if "current_c_rate" in features:
        capacity = rows["nominal_capacity_ah"]
        if not np.isfinite(capacity).all() or not capacity.gt(0).all():
            raise ValueError("C-rate requires a finite, positive nominal capacity.")
        rows["current_c_rate"] = rows["current_a"] / capacity
    return rows, digest


def default_data(dataset):
    """Locate the processed measurements for the selected dataset."""
    # Panasonic stores a prepared copy for each architecture.
    directory = ROOT / "data" / "processed_data" / dataset
    if dataset == "panasonic":
        directory /= MODEL.lower()
    return directory / "measurements.csv.gz"


def continuous_blocks(frame, fields, max_gap=GAP, min_step=0.5):
    """Keep acquisition order and break at missing, repeated or gapped timestamps."""
    # Apply validity limits before a reading can enter a model window.
    block_start = None
    values = frame[[TIME, *fields]].to_numpy(dtype=float)
    good = np.isfinite(values).all(axis=1)
    good &= frame["voltage_v"].between(2, 4.35).to_numpy()
    good &= frame["current_a"].between(-75, 75).to_numpy()
    good &= frame["temperature_c"].between(-40, 80).to_numpy()
    # Close the current block before a bad reading or an unexpected time step.
    for index, valid in enumerate(good):
        delta = values[index, 0] - values[index - 1, 0] if index else 0
        if block_start is not None and (not valid or not min_step <= delta <= max_gap or delta == 0):
            yield frame.iloc[block_start:index]
            block_start = None
        if valid and block_start is None:
            block_start = index
    # Yield the last open block even when the file ends without a break.
    if block_start is not None:
        yield frame.iloc[block_start:]


def windows(frame, scaler, stride=1, labeled=False, *, features=FEATURES, window=WINDOW):
    """Scale continuous recordings into windows and return their final rows."""
    # Keep model inputs and their final rows aligned so labels and metadata stay with each window.
    arrays = []
    endpoints = []
    fields = list(dict.fromkeys([*FEATURES, *features]))
    if labeled:
        fields.append(TARGET)
    # A window may use readings from only one experiment and segment.
    groups = [frame]
    identifiers = [field for field in ("experiment_id", "segment_id") if field in frame]
    if identifiers:
        run = frame[identifiers].ne(frame[identifiers].shift()).any(axis=1).cumsum()
        groups = (part for _, part in frame.groupby(run, sort=False))
    for group in groups:
        for block in continuous_blocks(group, fields):
            if len(block) < window:
                continue
            # Apply the training scaler before slicing overlapping windows.
            scaled = scaler.transform(block[list(features)]).astype("float32")
            view = np.lib.stride_tricks.sliding_window_view(scaled, window, axis=0)
            # Put readings before features and use the last reading as the SoC target.
            arrays.append(view[::stride].transpose(0, 2, 1).copy())
            endpoints.append(block.iloc[window - 1::stride])
    # Keep the expected input shape even when no block is long enough.
    if not arrays:
        return np.empty((0, window, len(features)), dtype="float32"), frame.iloc[:0]
    return np.concatenate(arrays), pd.concat(endpoints, ignore_index=True)


def build_windows(rows, scaler, features, window, stride, smoke=False):
    """Return scaled windows and labels from one split without crossing recordings."""
    # Reject a split with invalid windows or with no usable windows for one of its batteries.
    inputs, endpoints = windows(rows, scaler, stride, labeled=True, features=features, window=window)
    if not len(inputs) or not np.isfinite(inputs).all():
        raise ValueError("Expected usable windows with finite inputs for this split.")
    if set(endpoints["source_dataset"]) != set(rows["source_dataset"]):
        raise ValueError("The split must have usable windows for every source.")
    if smoke:
        # Keep a small sample from each source for a quick end-to-end check.
        selected = endpoints.groupby("source_dataset", sort=False).head(128).index
        return inputs[selected], endpoints.loc[selected]
    return inputs, endpoints


def default_artifacts(dataset):
    """Find the newest single-source run or its bundled benchmark."""
    # Find completed single-battery runs while skipping temporary save directories.
    directory = ROOT / "outputs" / "runs" / dataset / MODEL
    candidates = [
        path for path in directory.rglob("run.json")
        if not any(part.startswith(".run-") for part in path.relative_to(directory).parts)
    ]
    if candidates:
        return max(candidates, key=lambda path: path.stat().st_mtime).parent
    # Use the bundled checkpoint when there is no newer single-battery run.
    benchmark = ROOT / "legacy" / dataset
    if dataset == "panasonic":
        benchmark /= MODEL.lower()
    return benchmark / "results"


def error_metrics(errors):
    """Summarize a group of prediction errors in SoC percentage points."""
    # MAE gives each absolute error equal weight. RMSE gives larger errors more weight.
    return {
        "windows": len(errors),
        "mae_pp": float(errors.abs().mean()),
        "rmse_pp": float(np.sqrt(errors.pow(2).mean())),
    }


def main():
    """Score this script's split using the chosen run's model and scaler."""
    # Let the caller select a run directory and optionally supply its measurements file.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("combined", "lg", "panasonic"), type=str.lower)
    parser.add_argument("--artifacts", type=Path, help="run directory containing the model, scaler, and run.json")
    parser.add_argument("--data", type=Path, help="measurements file used by the run")
    args = parser.parse_args()
    # Require an explicit combined run so the score belongs to the intended candidate.
    if args.artifacts is None and args.dataset in (None, "combined"):
        parser.error("use --artifacts to choose a saved combined run")
    artifacts = args.artifacts or default_artifacts(args.dataset)
    # Check the model and dataset before loading the checkpoint.
    run = json.loads((artifacts / "run.json").read_text(encoding="utf-8"))
    dataset = args.dataset or run.get("dataset", "combined")
    if run.get("model", MODEL) != MODEL or run.get("dataset", dataset) != dataset:
        parser.error(f"choose a {MODEL} run matching the dataset")
    model_path = artifacts / f"{MODEL.lower()}.keras"
    if not model_path.is_file():
        parser.error(f"the run does not contain {MODEL.lower()}.keras")

    # Use the feature order recorded during training and recover the matching measurements.
    features = run.get("features", FEATURES)
    data_path = default_data(dataset)
    if "data" in run:
        data_path = ROOT / run["data"].replace("\\", "/")
    if dataset == "combined" and "data_sha256" not in run and data_path == default_data(dataset):
        # Earlier combined benchmarks used the original experiment assignments.
        data_path = data_path.parent / "original" / data_path.name
    data_path = args.data or data_path
    # Reuse the fitted scaler and build windows from this script’s split only.
    scaler = joblib.load(artifacts / "scaler.joblib")
    measurements, _ = read_measurements(data_path, dataset, features, run.get("data_sha256"))
    held_out = measurements.loc[measurements["split"].eq(SPLIT)]
    inputs, endpoints = build_windows(held_out, scaler, features, run.get("window", WINDOW), run["eval_stride"])

    # Load the trained model for prediction after checking the evaluation data.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    estimator = tf.keras.models.load_model(model_path, compile=False)
    predictions = estimator.predict(inputs, batch_size=run["batch_size"], verbose=0).ravel()
    # Convert SoC fraction differences into percentage points before scoring.
    errors = (predictions.astype(float) - endpoints[TARGET]) * 100
    if not np.isfinite(errors).all():
        raise ValueError(f"{MODEL} produced non-finite errors on the {SPLIT} split.")

    # Break down the errors so the overall score does not hide differences by battery or temperature.
    by_source = {
        source: error_metrics(group)
        for source, group in errors.groupby(endpoints["source_dataset"])
    }
    by_temperature = {}
    if "ambient_c" in endpoints:
        by_temperature = {
            f"{temperature:g}": error_metrics(group)
            for temperature, group in errors.groupby(endpoints["ambient_c"])
        }
    # Store the pooled score and the equal-weight average of the battery MAEs.
    report = {
        "model": MODEL,
        "dataset": dataset,
        "split": SPLIT,
        "features": features,
        "smoke": run.get("smoke", False),
        "pooled": error_metrics(errors),
        "by_source_dataset": by_source,
        "by_ambient_c": by_temperature,
        "equal_weight_dataset_mae_pp": float(np.mean([group["mae_pp"] for group in by_source.values()])),
    }
    # Include the fields used by the original single-battery test reports.
    if dataset != "combined" and SPLIT == "test":
        report.update(
            test_windows=len(errors), test_experiments=int(endpoints["experiment_id"].nunique()),
            mae_pp=report["pooled"]["mae_pp"], rmse_pp=report["pooled"]["rmse_pp"],
            max_abs_error_pp=float(errors.abs().max()),
        )
    # Write the metrics beside the checkpoint so the viewer can find the right scores.
    output = json.dumps(report, indent=2)
    if "dataset" in run:
        (artifacts / f"{SPLIT}_metrics.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
