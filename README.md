# Intelligent Battery State of Charge Estimation

This repository organizes reproducible **LSTM** and **GRU** State-of-Charge (SoC) benchmarks across two lithium-ion battery datasets:

* **LG 18650HG2** — Phillip Kollmeyer et al. (2020), Mendeley Data V3, DOI `10.17632/cp3473x7xv.3`. [Legacy pipeline](legacy/lg/)
* **Panasonic NCR18650PF** — Phillip Kollmeyer (2018), Mendeley Data V1, DOI `10.17632/wykht8y7tg.1`. [Legacy pipeline](legacy/panasonic/)

Each model estimates present SoC from the latest **60 one-second readings** of `voltage_v`, `current_a`, and `temperature_c`.

## Repository Layout

```text
battery-soc-estimation/
├── common.py                 # Shared feature & sliding-window utilities
├── dashboard.py              # Unified Streamlit app (select LG or Panasonic, LSTM or GRU)
├── preprocessing.py          # Combine LG and Panasonic and assign seed-42 splits
├── requirements.txt          # Python dependencies
├── BENCHMARK_COMPARISON.md   # Side-by-side metrics across both datasets
├── data/
│   ├── original_src/        # Unchanged publisher ZIPs, stored locally
│   │   ├── lg/               # hg2.zip and extracted/
│   │   └── panasonic/        # panasonic-source.zip and extracted/
│   └── processed_data/      # Prepared measurements and model inputs
│       ├── combined/
│       ├── lg/
│       └── panasonic/
│           ├── lstm/
│           └── gru/
├── Model/
│   ├── LSTM/                # train.py, validate.py, and test.py
│   └── GRU/                 # train.py, validate.py, and test.py
├── outputs/                  # Run index, checkpoints, metrics, and plots
└── legacy/
    ├── lg/                    # Original LG pipeline and checkpoint files
    └── panasonic/             # Original Panasonic pipeline and checkpoint files
```

The preprocessing commands read the publisher archives directly and download them to `data/original_src/` if they are missing. To inspect the original files, open the ZIP into `extracted/` under its dataset folder. The local extracted copies keep the publisher's internal subfolders, with the ZIP's single enclosing folder omitted. Git ignores the archives and extracted data. Each processed dataset records the source URL and SHA-256 in `source.json`. [LG v3](https://data.mendeley.com/datasets/cp3473x7xv/3) · [Panasonic v1](https://data.mendeley.com/datasets/wykht8y7tg/1)

The raw measurements and options for combining datasets are described in the [data similarity report](data/DATA_SIMILARITY_REPORT.md).

## Benchmark Summary

| Dataset | Model | Test MAE (pp) | Test RMSE (pp) | Max Abs Error (pp) | Test Windows | Batched Inference (ms/window) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **LG 18650HG2** | LSTM | 1.253 | 1.722 | 9.419 | 13,044 | 0.404 |
| **LG 18650HG2** | GRU | 1.322 | 1.786 | 9.788 | 13,044 | 0.273 |
| **Panasonic NCR18650PF** | LSTM | 1.528 | 2.028 | 10.648 | 7,681 | 0.170 |
| **Panasonic NCR18650PF** | GRU | 1.647 | 2.188 | 10.672 | 7,681 | 0.100 |

Errors are against a nominal-capacity, coulomb-counted reference on held-out recordings. The timing column measures batched CPU throughput, excluding preprocessing. See [BENCHMARK_COMPARISON.md](BENCHMARK_COMPARISON.md) for the baseline and the breakdown by temperature.

## Run on Windows

Use a **Python 3.11 or 3.12** virtual environment (TensorFlow 2.19.1 does not support Python 3.13+):

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

### Launch the Unified Dashboard

```powershell
.venv/Scripts/python.exe -m streamlit run dashboard.py
```

In the dashboard, select either **LG 18650HG2** or **Panasonic NCR18650PF**, choose **LSTM** or **GRU**, and run inference on the built-in held-out demo CSV or upload your own 1 Hz CSV (`time_s,voltage_v,current_a,temperature_c`).

### Combine Data and Run a Model

See the [model README](Model/README.md) for commands and the [run index](outputs/INDEX.md) for the saved models and completed results.

Run `preprocessing.py` from the repository root. It joins the two measurement sources with their experiment manifests and writes `data/processed_data/combined/measurements.csv.gz`. It randomly assigns whole experiments within each source using `random_state=42` and a 70/15/15 training, validation, and test split.

```powershell
.venv/Scripts/python.exe preprocessing.py
.venv/Scripts/python.exe Model/LSTM/train.py --out outputs/runs/combined/LSTM/baseline
.venv/Scripts/python.exe Model/LSTM/validate.py --artifacts outputs/runs/combined/LSTM/baseline
.venv/Scripts/python.exe Model/LSTM/test.py --artifacts outputs/runs/combined/LSTM/baseline
.venv/Scripts/python.exe outputs/view.py
```

Use the same commands in `Model/GRU/` for the GRU. Omitting `--out` creates a timestamped candidate directory. Pass `--features` followed by input names in order to compare feature sets. The default inputs are `voltage_v current_a temperature_c`. The workflow also supports `ambient_c` and `current_c_rate`. Training fits one scaler on the combined training rows and chooses the checkpoint by validation MAE.

Compare candidates using `equal_weight_dataset_mae_pp` from `validation_metrics.json`. After selecting a run, pass that run's directory to `test.py --artifacts`. Both evaluation commands save MAE and RMSE in SoC percentage points, pooled and by dataset and chamber temperature.

For the original single-dataset benchmarks, use `train.py` or `test.py` with `--dataset lg` or `--dataset panasonic`. The dashboard uses the bundled benchmark models. [Preprocessing and model plan](plan.md)

### Re-run Preprocessing

```powershell
.venv/Scripts/python.exe legacy/lg/prepare.py
.venv/Scripts/python.exe legacy/panasonic/lstm/preprocess.py
.venv/Scripts/python.exe legacy/panasonic/gru/preprocess.py
```
