# Combined LG and Panasonic Model Benchmark

This benchmark used the original experiment assignments. The [output index](../outputs/INDEX.md) also shows the later runs using random state 42.

The benchmark measures how well one LSTM or one GRU estimates state of charge across both LG 18650HG2 and Panasonic NCR18650PF recordings. Each architecture compares three feature sets on validation. The candidate with the lowest equal-weight average of the two source MAEs is selected for held-out testing.

## Data and Training Setup

`preprocessing.py` combines the accepted 1 Hz readings, preserves their source-specific SoC labels and original splits, and attaches the chamber setpoint from each experiment manifest. The recorded capacity is 3.0 Ah for LG and 2.9 Ah for Panasonic. [Preprocessing plan](../plan.md) · [Raw data comparison](../data/DATA_SIMILARITY_REPORT.md)

| Split | Readings | Experiments | LG windows | Panasonic windows | Total windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 242,575 | 35 | 10,150 | 4,641 | 14,791 |
| Validation | 68,729 | 10 | 6,237 | 6,961 | 13,198 |
| Test | 106,629 | 15 | 13,044 | 7,681 | 20,725 |

Each window contains 60 readings from one continuous segment, with the last reading's reference SoC as its target. The stride is 16 for training and 5 for validation and test. Each candidate fits a z-score scaler using only the 242,575 training readings. The same scaler and feature order are used for validation and test.

| Candidate | Inputs in order |
| --- | --- |
| Voltage and current | Terminal voltage, signed current |
| Case temperature | Terminal voltage, signed current, measured battery case temperature |
| Ambient temperature | Terminal voltage, signed current, measured battery case temperature, chamber temperature setpoint |

Runs use a seed of 146, batch size 128, and a budget of 18 epochs. Adam minimizes mean squared error. Early stopping monitors validation MAE with patience of four epochs and restores the best checkpoint. The runs used TensorFlow 2.20.0 and Keras 3.15.1.

## Validation and Candidate Selection

All six candidates ran 18 epochs. The best epoch is based on pooled validation MAE. The equal-weight validation MAE averages the LG and Panasonic MAEs and determines the chosen feature set. All reported errors are in SoC percentage points.

| Architecture | Candidate | Best epoch | Pooled MAE | Pooled RMSE | LG MAE | Panasonic MAE | Equal-weight MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | Voltage and current | 18 | 3.225 | 4.411 | 3.054 | 3.378 | 3.216 |
| LSTM | Case temperature | 17 | 2.655 | 3.658 | 2.371 | 2.909 | 2.640 |
| LSTM | **Ambient temperature** | 16 | 1.851 | 2.526 | 1.861 | 1.842 | 1.852 |
| GRU | Voltage and current | 18 | 3.148 | 4.296 | 2.728 | 3.525 | 3.126 |
| GRU | Case temperature | 18 | 2.348 | 3.311 | 2.061 | 2.606 | 2.333 |
| GRU | **Ambient temperature** | 18 | 1.692 | 2.345 | 1.567 | 1.804 | 1.685 |

Adding the chamber setpoint gave both architectures their lowest equal-weight validation MAE. The selected models require `voltage_v`, `current_a`, `temperature_c`, and `ambient_c`, in that order.

## Held-Out Test Results

Only the selected candidate for each architecture was evaluated on the test split. Both models scored the same 20,725 windows across 15 held-out recordings.

| Test group | Windows | LSTM MAE | LSTM RMSE | GRU MAE | GRU RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 20,725 | 1.823 | 2.543 | 1.804 | 2.440 |
| LG | 13,044 | 1.852 | 2.557 | 1.668 | 2.276 |
| Panasonic | 7,681 | 1.774 | 2.519 | 2.035 | 2.697 |

GRU had the lower pooled test error and lower MAE on LG. LSTM had lower MAE on Panasonic and the lower equal-weight test MAE across the two datasets (1.813 pp for LSTM, 1.852 pp for GRU). The separate-source benchmarks reached lower per-source MAE in their original runs, which used a different checkpoint criterion and TensorFlow version. [Separate-source benchmark results](../BENCHMARK_COMPARISON.md)

### Results by Chamber Setpoint

| Chamber setpoint (°C) | Windows | LSTM MAE | LSTM RMSE | GRU MAE | GRU RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| −20 | 2,665 | 2.667 | 3.659 | 2.444 | 3.371 |
| −10 | 3,596 | 2.341 | 3.128 | 2.153 | 2.780 |
| 0 | 4,175 | 1.563 | 2.086 | 1.521 | 1.987 |
| 10 | 4,848 | 1.464 | 1.949 | 1.532 | 1.938 |
| 25 | 5,441 | 1.586 | 2.211 | 1.720 | 2.374 |

Both models had their highest temperature-group MAE at −20 °C. All 40 °C recordings are in training. The benchmark covers one physical cell from each source and measures performance on held-out recordings from those cells.

## Saved Runs

The local run folders contain the Keras models, fitted scalers, ordered feature lists, training histories, and JSON metrics. Each validation file includes the per-dataset and per-temperature breakdown.

- LSTM. [Candidate files](../outputs/runs/combined/LSTM/20261128T185630158Z/) · [Validation selection](../outputs/runs/combined/LSTM/20261128T185630158Z/selection.json) · [Selected test metrics](../outputs/runs/combined/LSTM/20261128T185630158Z/ambient_temperature/test_metrics.json)
- GRU. [Candidate files](../outputs/runs/combined/GRU/20261128T185630158Z/) · [Validation selection](../outputs/runs/combined/GRU/20261128T185630158Z/selection.json) · [Selected test metrics](../outputs/runs/combined/GRU/20261128T185630158Z/ambient_temperature/test_metrics.json)
