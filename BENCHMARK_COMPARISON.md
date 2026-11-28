# Benchmark Comparison: LG 18650HG2 vs Panasonic NCR18650PF

Both datasets use the same input features (`voltage_v`, `current_a`, `temperature_c`), 60-second sliding windows (`1 Hz`), and identical recurrent architectures:
* **LSTM** (`30,369` parameters): `LSTM(64, return_sequences=True) → Dropout(0.2) → LSTM(32) → Dense(16, relu) → Dense(1, sigmoid)`
* **GRU** (`23,201` parameters): `GRU(64, return_sequences=True) → Dropout(0.2) → GRU(32) → Dense(16, relu) → Dense(1, sigmoid)`

## Held-Out Test Results

| Dataset | Model | MAE (pp) | RMSE (pp) | Max Abs Error (pp) | Epochs (Best) | Train Time (s) | Inference (ms/window) | Test Windows | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LG 18650HG2 | LSTM | 1.253 | 1.722 | 9.419 | 15 (11) | 167.2 | 0.404 | 13,044 | [lg/results/comparison.csv](lg/results/comparison.csv) |
| LG 18650HG2 | GRU | 1.322 | 1.786 | 9.788 | 18 (16) | 194.6 | 0.273 | 13,044 | [lg/results/comparison.csv](lg/results/comparison.csv) |
| Panasonic NCR18650PF | LSTM | 1.528 | 2.028 | 10.648 | 17 (13) | 45.9 | 0.170 | 7,681 | [panasonic/lstm/results/comparison.csv](panasonic/lstm/results/comparison.csv) |
| Panasonic NCR18650PF | GRU | 1.647 | 2.188 | 10.672 | 18 (16) | 44.7 | 0.100 | 7,681 | [panasonic/gru/results/comparison.csv](panasonic/gru/results/comparison.csv) |


The reference is nominal-capacity coulomb counting on held-out recordings. Timing is warmed batched CPU throughput and excludes preprocessing. Each dataset represents one cell and one split.

## Single-reading baseline

Ordinary least squares uses voltage, signed current, and case temperature from only the final row of each window. It is fitted separately for each dataset on the same training endpoints as the recurrent models. Predictions are clipped to 0–100% and scored on the same test endpoints. Training and evaluation strides are 16 and 5, respectively. All error columns are in percentage points.

| Dataset | Train windows | Test windows | MAE | RMSE | Max absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| LG | 10,150 | 13,044 | 7.009 | 9.474 | 48.515 |
| Panasonic | 4,641 | 7,681 | 8.007 | 10.349 | 52.221 |

## Test MAE by chamber temperature

Values are in percentage points and are calculated from the saved recurrent model predictions. Windows overlap and counts differ by temperature.

| Dataset | Chamber temperature (°C) | Test windows | LSTM MAE | GRU MAE |
| --- | ---: | ---: | ---: | ---: |
| LG | -20 | 1,726 | 1.843 | 1.669 |
| LG | -10 | 2,442 | 1.749 | 1.898 |
| LG | 0 | 2,724 | 1.320 | 1.402 |
| LG | 10 | 2,992 | 1.032 | 1.204 |
| LG | 25 | 3,160 | 0.698 | 0.731 |
| Panasonic | -20 | 939 | 2.556 | 2.887 |
| Panasonic | -10 | 1,154 | 2.072 | 2.345 |
| Panasonic | 0 | 1,451 | 1.847 | 1.534 |
| Panasonic | 10 | 1,856 | 1.168 | 1.208 |
| Panasonic | 25 | 2,281 | 0.920 | 1.213 |
