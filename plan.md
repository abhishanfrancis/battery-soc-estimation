# Plan for Combining the LG and Panasonic Battery Datasets

## 1. Build one combined measurements file

Create `data/processed_data/combined/measurements.csv.gz` with one row per accepted 1 Hz reading. Use the existing processed LG and Panasonic measurements as inputs for the first version. Their source pipelines already screen the original drive cycles, resample them, and calculate the SoC reference.

1. Read `data/processed_data/lg/measurements.csv.gz` and `data/processed_data/panasonic/lstm/measurements.csv.gz`. Use one Panasonic copy because its LSTM and GRU measurements represent the same recordings.
2. Join each source to its own `experiments.csv` by `experiment_id`. Get the chamber setpoint from `ambient_c` and confirm that each included experiment has exactly one manifest entry and a matching split.
3. Add `source_dataset` as `lg` or `panasonic`, prefix the experiment IDs with that source, and add `nominal_capacity_ah` as 3.0 for LG and 2.9 for Panasonic. Keep each recording and segment in acquisition order.
4. Append the two tables. Keep the original physical units in the combined file so it can be audited and reused for different feature selections.

| Column | Meaning and use |
| --- | --- |
| `source_dataset`, `experiment_id`, `segment_id` | Identify the source and recording boundaries. Use them for grouping, split checks, and reporting. |
| `time_s` | Elapsed time in seconds. Use it to order and check readings within segments. |
| `voltage_v`, `current_a`, `temperature_c` | Terminal voltage, signed current, and measured battery case temperature. These are the baseline input features. |
| `ambient_c` | Chamber temperature setting, constant within an experiment. Keep it for reporting and test it as an input if it will be available during prediction. |
| `nominal_capacity_ah` | Cell capacity used to calculate the SoC label. Also supports a C-rate feature trial if capacity is known during prediction. |
| `reference_soc` | Prediction target as a fraction between 0 and 1. Preserve the existing reference, calculated as `1 + (Ah[t] - Ah[0]) / nominal_capacity_ah` for each cell. |
| `split` | Existing experiment assignment of `train`, `validation`, or `test`. |

## 2. Split by experiment before fitting transformations

Store the three splits in the combined file using the `split` column. The training pipeline reads the same file and filters it into three tables. Keep every row of an experiment in its existing split, including rows from different segments. This preserves the benchmark and prevents overlapping 60-second windows from sharing samples across splits.

| Split | Starting row count | Role |
| --- | ---: | --- |
| Train | 242,575 | Fit preprocessing statistics and model weights. |
| Validation | 68,729 | Choose features and scaling, tune the model, and select its checkpoint. |
| Test | 106,629 | Measure the final model after feature and model settings are fixed. |

Expect **417,933 rows** for the current source files. Reuse the benchmark windowing rules for the first pooled run. Build windows of 60 readings within a continuous segment of one experiment, use the last reading's `reference_soc` as the target, and use strides of 16 for training and 5 for validation and test. [Data similarity report](data/DATA_SIMILARITY_REPORT.md)

## 3. Transform only the columns needed by the model

| Columns | Planned treatment | Why |
| --- | --- | --- |
| `voltage_v`, `current_a`, `temperature_c` | Standardize with a pooled training mean and standard deviation for each column. | Volts, amps, and degrees Celsius have different scales. Standardization puts the inputs on comparable numerical scales and retains variation around the training mean. |
| `ambient_c` | Keep in °C for reporting. If selected as an input, standardize it using the same training-only procedure. | The measured case temperature and the chamber setpoint capture different information. The setpoint is usable as a feature when it is known at prediction time. |
| `current_a / nominal_capacity_ah` | Optionally compare signed C-rate with signed amperes. Calculate it before standardizing the selected current feature. | C-rate expresses the current relative to the capacity of each cell. Check on validation whether it improves pooled performance. |
| `reference_soc` | Keep as a fraction from 0 to 1. Convert errors to percentage points for reporting. | The existing models use a sigmoid output, which already matches the target scale. |
| Source, experiment, segment, time, split, and capacity metadata | Keep in their original form for grouping, ordering, quality checks, and feature construction. | These fields preserve the structure of the dataset and support reproducible evaluation. |

Use z-score standardization as the baseline. Apply `(x - training_mean) / training_std` with **the same fitted scaler** to training, validation, test, and future prediction inputs. Save the scaler and ordered feature list with each model. Check for missing or non-finite values before scaling, and apply existing validity and gap rules before producing windows.

If valid extreme readings make the baseline unstable, compare median-and-IQR scaling using training rows to fit it and validation to decide. Consider min–max scaling only as a separate validation trial using training minima and maxima. Allow held-out values to fall outside the fitted min–max range because they can represent real operating conditions.

## 4. Select features and verify the pipeline

1. Compare voltage and current, then add case temperature, then add ambient temperature if it will be available during prediction. Keep the split assignments, model architecture, and training settings fixed while comparing features.
2. Use validation MAE in SoC percentage points for selection. Compare errors for LG and Panasonic separately and by chamber temperature. Use the equal-weight average of the LG and Panasonic validation MAEs to compare runs so both sources contribute equally to the decision.
3. Verify that the combined file has the expected row counts, both sources appear in each split, experiment IDs are disjoint across splits, windows stay inside segments, and all model inputs are finite after transformation. Confirm that only training rows contributed scaler statistics.
4. Run the fixed model on the held-out test data. Report pooled and per-dataset MAE and RMSE, plus results by chamber temperature where the test set has coverage. The current 40 °C recordings are in training, so a 40 °C performance estimate requires an independent test recording.

## 5. Code readability and edit timestamps

- Keep the implementation simple. Use clear names and straightforward Python and pandas operations. Keep the main flow easy to follow from loading and combining the data through splitting, scaling, and creating windows. Extract a helper when it clarifies a step or serves multiple callers.
- Use plain-language comments for decisions a reader might miss, such as keeping complete experiments together and fitting the scaler on training data. Add short docstrings that explain what each function takes and returns.
- Use four spaces for indentation and blank lines between logical steps and top-level functions. Break long expressions across readable lines.
- Add one edit timestamp near the top of each Python file created or changed for this plan, using the format `# Last edited: YYYY-MM-DD HH:mm IST (UTC+05:30)`. Put it in a comment or in the module docstring and update it when the code changes. It records the time of the source edit.

## 6. Phase 2 model training, validation, and testing

After Phase 1 produces the combined measurements file, give both models the same three commands. Update the existing `train.py` and `test.py` entry points and add `validate.py` in each model folder.

| Step | LSTM script | GRU script |
| --- | --- | --- |
| Train | `Model/LSTM/train.py` | `Model/GRU/train.py` |
| Validate | `Model/LSTM/validate.py` | `Model/GRU/validate.py` |
| Test | `Model/LSTM/test.py` | `Model/GRU/test.py` |

1. **Train.** Read the combined file, filter by `split`, fit the scaler on training rows, and build training and validation windows using that scaler. Train on the training windows and use validation for checkpoint selection. Save each candidate's model, `scaler.joblib`, and `run.json` with its feature names in input order and its window settings. Keep candidate runs available for comparison.
2. **Validate.** Load a saved candidate, its scaler, and its feature order. Score the validation split and report MAE and RMSE in SoC percentage points, pooled and by source dataset and temperature. Use the validation results to compare feature sets and select a run.
3. **Test.** Load the selected run and use its saved scaler, feature order, and window settings to score the test split. Report the final MAE and RMSE using the same breakdown. Keep the test results for final reporting after selection.

Follow section 5 for every Python file created or edited in Phase 2. Keep the scripts easy to explain, with meaningful names, plain-language comments, clear spacing, and an edit timestamp. Reuse the existing split, windowing, and scoring logic where it fits, and keep the visible flow of each script clear.
