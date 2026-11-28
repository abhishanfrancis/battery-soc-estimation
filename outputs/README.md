# Model Outputs

Open the [run index](INDEX.md) to compare results. Each run page links to its learning curves, Keras checkpoint, fitted scaler, feature order, and validation and test scores by dataset and chamber temperature.

Refresh the index after training or scoring another run.

```powershell
.venv/Scripts/python.exe outputs/view.py
```

Full runs are saved in `outputs/runs/<dataset>/<model>/<run>/`. Smoke runs go in `outputs/smoke/`. The original pooled benchmark is listed separately because it used the project's previous experiment assignments. [Model commands](../Model/README.md) · [Original benchmark](../Model/POOLED_BENCHMARK_REPORT.md)
