# LG and Panasonic Data Similarity for Joint Preprocessing

LG 18650HG2 and Panasonic NCR18650PF can feed one preprocessing pipeline and one pooled set of 60-sample model windows. Their benchmark drive cycles share the same core measurements, units, and nominal 10 Hz sampling. Keep each recording's time boundaries and state-of-charge reference, and retain the source dataset so model errors can be measured separately.

## Source measurements

The comparison covers all 46 LG Mixed recordings and 20 Panasonic numbered drive-cycle recordings that the current preprocessing scripts consider. The raw statistics include the six LG recordings that the pipeline later excludes. The archives also contain files for other test types and alternate copies of measurements. The LG publisher describes its original CSV and MATLAB files as equivalent, and the Panasonic publisher identifies overlaps between long recordings and their shorter drive-cycle files. For a first pooled benchmark, use the selected MATLAB recordings. [LG archive](https://data.mendeley.com/datasets/cp3473x7xv/3) · [Panasonic archive](https://data.mendeley.com/datasets/wykht8y7tg/1)

Both MATLAB archives store the selected cycles as a `meas` structure with `Time`, `TimeStamp`, `Voltage`, `Current`, `Battery_Temp_degC`, `Ah`, `Wh`, and `Power`. Panasonic also includes `Chamber_Temp_degC`. Use measured case temperature as the shared model input. Preserve chamber temperature where it exists and keep the nominal ambient setpoint as experiment metadata.

| Property | LG 18650HG2 | Panasonic NCR18650PF |
| --- | ---: | ---: |
| Nominal capacity | 3.0 Ah | 2.9 Ah |
| Candidate drive cycles | 46 | 20 |
| Raw samples in candidate cycles | 2,733,985 | 1,569,627 |
| Ambient setpoints (°C) | −20, −10, 0, 10, 25, 40 | −20, −10, 0, 10, 25 |
| Median within-file time step | 0.100 s | 0.100 s |
| Within-file steps from 0.09 to 0.11 s | 99.84% | 99.31% |
| Non-positive within-file time steps | 4,192 | 19 |
| Within-file steps longer than 0.25 s | 1 | 156 |
| Cycles accepted by the current pipeline | 40 | 20 |

LG screening excluded five short 40 °C discharges and one −10 °C recording whose integrated current disagreed with the cycler counter by 0.117 Ah. The retained LG recordings still contained 27 non-positive time steps. Keep the gap and timestamp checks for both datasets. [LG experiment manifest](processed_data/lg/experiments.csv)

The following are sample-weighted percentiles from the raw candidate cycles. Voltage and temperature ranges overlap. The Panasonic voltage distribution reaches lower values, and the LG dataset extends to warmer temperatures. The signed current distributions also differ when expressed in C-rate, calculated by dividing current in amperes by nominal capacity in ampere-hours.

| Raw quantity | LG P1 / median / P99 | Panasonic P1 / median / P99 |
| --- | ---: | ---: |
| Terminal voltage (V) | 2.946 / 3.665 / 4.191 | 2.511 / 3.604 / 4.108 |
| Signed current (A) | −9.085 / −0.564 / 4.437 | −7.647 / −0.541 / 3.534 |
| Case temperature (°C) | −19.56 / 9.25 / 39.12 | −18.18 / 11.20 / 28.77 |
| Signed current in C-rate | −3.028 / −0.188 / 1.479 | −2.637 / −0.187 / 1.219 |

Both publishers remix some of the same driving profiles. LG scaled the workload for a compact EV and limited cold regenerative current. Panasonic scaled its workload for an electric pickup truck and removed regeneration below 10 °C. The publishers also used different discharge endpoints. Across accepted recordings, the resulting nominal-capacity reference spans 13.66–100% for LG and 3.51–100% for Panasonic. Panasonic supplies the examples below LG's minimum reference SoC. The three accepted 40 °C experiments are all LG training recordings. [LG experiment manifest](processed_data/lg/experiments.csv) · [Panasonic experiment manifest](processed_data/panasonic/lstm/experiments.csv)

## Shared preprocessing and pooled batch

1. Load the eligible drive cycles and map them to `time_s`, `voltage_v`, `current_a`, and `temperature_c`. Retain `source_dataset`, a dataset-prefixed `experiment_id`, `segment_id`, `ambient_c`, and `nominal_capacity_ah`.
2. Screen each recording for a credible full-charge start and check the cycler `Ah` counter against signed-current integration. Calculate `reference_soc = 1 + (Ah[t] - Ah[0]) / nominal_capacity_ah` with the capacity for that cell. Use voltage, signed current, and case temperature as model inputs.
3. Split recordings at invalid values, non-increasing time, and raw gaps over 0.25 seconds. Pick the nearest real reading within 0.13 seconds of each whole second. Form 60-reading windows within a single experiment and segment, with the final reading as the target.
4. Keep complete experiments in one split. Fit one scaler using the pooled training rows and use it for all three splits. Concatenate windows within each split. Monitor the dataset mix during training and report pooled and per-dataset error, including results by temperature and SoC band. To test unseen driving profiles, group repeated recordings and shared profile variants before splitting. To test transfer, hold out an entire source dataset in a separate experiment. One tested cell per source limits what that experiment can establish about new cells.

An in-memory feasibility check used the existing accepted 1 Hz measurements, one scaler fitted on pooled training rows, and the current strides of 16 for training and 5 for validation and test. The resulting tensors used three features per reading, contained finite values, and preserved the existing experiment splits.

| Split | Pooled 1 Hz rows | LG windows | Panasonic windows | Pooled windows |
| --- | ---: | ---: | ---: | ---: |
| Training | 242,575 | 10,150 | 4,641 | 14,791 |
| Validation | 68,729 | 6,237 | 6,961 | 13,198 |
| Test | 106,629 | 13,044 | 7,681 | 20,725 |

LG provides about 69% of the training windows. The subsequent combined benchmark trained and validated both architectures and tested the chosen candidates on the held-out recordings. [Combined benchmark results](../Model/POOLED_BENCHMARK_REPORT.md) · [Separate-source benchmark results](../BENCHMARK_COMPARISON.md)
