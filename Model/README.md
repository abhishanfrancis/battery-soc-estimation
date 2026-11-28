# Training LSTM and GRU on the Combined Battery Dataset

Run the commands from the repository root in PowerShell after installing the dependencies. The combined file includes LG 18650HG2 and Panasonic NCR18650PF readings and target SoC in the range 0 to 1. Preprocessing uses `random_state=42` to assign whole experiments within each source to training, validation, and test in a 70/15/15 ratio.

For an interactive walkthrough, open the training and test notebooks in a Python kernel with the project dependencies installed. Set the test notebook's `RUN_DIR` to the candidate chosen on validation. [LSTM training](LSTM/train.ipynb) · [LSTM test](LSTM/test.ipynb) · [GRU training](GRU/train.ipynb) · [GRU test](GRU/test.ipynb)

```powershell
$python = '.venv/Scripts/python.exe'
& $python preprocessing.py
```

## Train a Candidate

Each script contains the full implementation for its own step. Training saves a `.keras` checkpoint, scaler, and settings in one run folder. The validation and test commands for that architecture both accept the same directory via `--artifacts`. [LSTM training code](LSTM/train.py) · [GRU training code](GRU/train.py)

Set `$architecture` to `LSTM` or `GRU`. Give each candidate a new `--out` directory. Omitting `--out` creates a timestamped run directory. Leave `--features` out to use voltage, signed current, and measured case temperature.

```powershell
$architecture = 'LSTM'
$model = "Model/$architecture"
$runs = "outputs/runs/combined/$architecture/my-comparison"

& $python "$model/train.py" --out "$runs/voltage_current" --features voltage_v current_a
& $python "$model/train.py" --out "$runs/case_temperature" --features voltage_v current_a temperature_c
& $python "$model/train.py" --out "$runs/ambient_temperature" --features voltage_v current_a temperature_c ambient_c
```

The ambient feature requires a chamber setpoint or equivalent ambient input at prediction time. Use `current_c_rate` in place of `current_a` to try capacity-normalized current. Each run fits the scaler on pooled training rows, builds 60-reading windows inside each continuous segment, and chooses the best checkpoint by validation MAE. The candidate directory contains the Keras model, `scaler.joblib`, `run.json`, and `history.csv`.

## Validate and Select a Candidate

```powershell
& $python "$model/validate.py" --artifacts "$runs/voltage_current"
& $python "$model/validate.py" --artifacts "$runs/case_temperature"
& $python "$model/validate.py" --artifacts "$runs/ambient_temperature"
```

The validation command loads the saved scaler and feature order. Compare `equal_weight_dataset_mae_pp` in each `validation_metrics.json`. It averages the LG and Panasonic MAEs so each source has equal influence on the choice. Also check the per-dataset and chamber-temperature breakdowns.

## Test the Selected Candidate

Set `$selected` to the candidate chosen on validation, then run the test command once the feature set and checkpoint are fixed.

```powershell
$selected = "$runs/case_temperature"
& $python "$model/test.py" --artifacts $selected
```

The report is written to `test_metrics.json`. It includes pooled MAE and RMSE and the same metrics by source and chamber temperature, in SoC percentage points. Run `python outputs/view.py` to refresh the browsable index. Use `python preprocessing.py --split original` to regenerate the measurements for the historical pooled benchmark. [Output index](../outputs/INDEX.md) · [Original benchmark](POOLED_BENCHMARK_REPORT.md)
