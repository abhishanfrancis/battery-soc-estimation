"""Train and save a standalone LSTM state-of-charge model."""
# Last edited: 2026-11-29 02:26 IST (UTC+05:30)

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["voltage_v", "current_a", "temperature_c"]
TIME = "time_s"
TARGET = "reference_soc"
WINDOW = 60
GAP = 1.5
MODEL = "LSTM"
TRAIN_STRIDE = 16
EVAL_STRIDE = 5
SEED = 146
BATCH_SIZE = 128


def build_model(window, feature_count):
    """Build the LSTM that maps a window of readings to one SoC fraction."""
    from tensorflow import keras

    # The first recurrent layer passes on all time steps. The second reduces them to one summary.
    return keras.Sequential([
        keras.Input(shape=(window, feature_count)),
        keras.layers.LSTM(64, return_sequences=True),
        # Drop a fifth of the activations during training to reduce overfitting.
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32),
        # Turn the recurrent summary into signals the SoC output layer can use.
        keras.layers.Dense(16, activation="relu"),
        # Keep the prediction between 0 and 1 to match the reference SoC.
        keras.layers.Dense(1, activation="sigmoid"),
    ])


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


def train(args):
    """Train and save one candidate using only the training and validation splits."""
    # Preserve the selected order because each input position has a different meaning.
    features = args.features or FEATURES
    if len(features) != len(set(features)):
        raise ValueError("Choose each model feature at most once.")

    # Give each candidate its own directory so a new fit cannot overwrite an earlier run.
    data_path = (args.data or default_data(args.dataset)).resolve()
    if data_path.is_dir():
        data_path /= "measurements.csv.gz"
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_kind = "smoke" if args.smoke else "runs"
    destination = (args.out or ROOT / "outputs" / output_kind / args.dataset / MODEL / run_name).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new run directory. This one already exists: {destination}")

    # Use training rows for fitting and validation rows for checkpoint selection.
    measurements, digest = read_measurements(data_path, args.dataset, features)
    training = measurements.loc[measurements["split"].eq("train")]
    validation = measurements.loc[measurements["split"].eq("validation")]

    # Fit the scaler only on training rows so evaluation data cannot influence it.
    if not np.isfinite(training[features].to_numpy(dtype=float)).all():
        raise ValueError("Training features must be finite before scaling.")
    scaler = StandardScaler().fit(training[features])
    # Apply the same scaler and feature order to both splits.
    x_train, train_endpoints = build_windows(training, scaler, features, WINDOW, TRAIN_STRIDE, args.smoke)
    x_val, val_endpoints = build_windows(validation, scaler, features, WINDOW, EVAL_STRIDE, args.smoke)

    # Load TensorFlow when training starts so command-line help stays lightweight.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    # Configure CPU threads and the model seed before building the network.
    tf.config.threading.set_intra_op_parallelism_threads(args.threads or 2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    estimator = build_model(WINDOW, len(features))
    estimator.compile(optimizer="adam", loss="mse", metrics=["mae"])
    # Keep the weights from the epoch with the lowest validation MAE.
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_mae", mode="min", patience=4, restore_best_weights=True,
    )
    # Fit against the last reading’s reference SoC and measure validation error after each epoch.
    history = estimator.fit(
        x_train, train_endpoints[TARGET].to_numpy(),
        validation_data=(x_val, val_endpoints[TARGET].to_numpy()),
        epochs=1 if args.smoke else args.epochs, batch_size=BATCH_SIZE, callbacks=[stop], verbose=2,
    )

    # Save the data fingerprint, input order, and window settings for validation and test.
    run = {
        "dataset": args.dataset,
        "model": MODEL,
        "data": (data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path).as_posix(),
        "data_sha256": digest,
        "features": features,
        "window": WINDOW,
        "train_stride": TRAIN_STRIDE,
        "eval_stride": EVAL_STRIDE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "scaler_training_rows": len(training),
        "train_windows": len(x_train),
        "validation_windows": len(x_val),
        "best_epoch": int(np.argmin(history.history["val_mae"])) + 1,
        "smoke": args.smoke,
    }

    # Publish a run once all of its artifacts have been written.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".run-") as directory:
        candidate = Path(directory) / "candidate"
        candidate.mkdir()
        estimator.save(candidate / f"{MODEL.lower()}.keras")
        joblib.dump(scaler, candidate / "scaler.joblib")
        # Store epoch-by-epoch scores so the output viewer can draw learning curves.
        history_table = pd.DataFrame(history.history)
        history_table.index += 1
        history_table.to_csv(candidate / "history.csv", index_label="epoch")
        (candidate / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        candidate.rename(destination)
    print(f"Saved model: {destination / (MODEL.lower() + '.keras')}")
    print(f"Use --artifacts for validation and test: {destination}")


def positive_int(text):
    """Read a positive integer from the command line."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("provide a positive integer")
    return value


def main():
    """Read training options and save a candidate."""
    # Expose the training inputs, run destination, and optional feature choices.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("combined", "lg", "panasonic"), default="combined", type=str.lower)
    parser.add_argument("--data", type=Path, help="measurement CSV or its directory")
    parser.add_argument("--out", type=Path, help="new run directory")
    parser.add_argument("--epochs", type=positive_int, default=18)
    parser.add_argument("--threads", type=positive_int)
    parser.add_argument("--smoke", action="store_true", help="train one epoch on a small subset")
    parser.add_argument("--features", nargs="+", choices=[*FEATURES, "ambient_c", "current_c_rate"])
    args = parser.parse_args()
    if args.dataset != "combined" and args.features is not None:
        parser.error("--features is available for the combined dataset")
    train(args)


if __name__ == "__main__":
    main()
