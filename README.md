# Data2MPC

Data2MPC turns offline control experiment time series into a validated
discrete-time linear model and a simulated linear MPC controller. It is aimed
at researchers, students, and controls engineers who already have logged
`x/u/y/ref` data and want a reproducible path from data cleaning to model
identification, validation, controller construction, closed-loop simulation,
and report export.

The MVP scope is intentionally narrow: offline linear system identification
and linear MPC. Data2MPC does not provide hardware interfaces, real-time
execution, nonlinear MPC, MHE, GUI tooling, or formal safety guarantees.

## Quick Start

```bash
git clone https://github.com/kitty-violet/data2mpc.git
cd data2mpc

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

python examples/double_integrator/generate_data.py \
  --out examples/double_integrator/data.csv

data2mpc fit examples/double_integrator/config.yaml
data2mpc validate examples/double_integrator/config.yaml
data2mpc build-controller examples/double_integrator/config.yaml
data2mpc simulate examples/double_integrator/config.yaml
data2mpc export-report examples/double_integrator/config.yaml
```

On Windows PowerShell, activate the virtual environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## What It Does

1. Loads experiment logs from CSV or Parquet. Relative paths in YAML are
   resolved from the config file's directory first.
2. Validates the declared data schema and required columns.
3. Splits training and validation data by episode or time.
4. Sorts, de-duplicates, interpolates, and optionally smooths signals.
5. Fits an affine discrete model:

   ```text
   x[k+1] = A x[k] + B u[k] + c
   ```

6. Reports validation metrics such as RMSE, MAE, R2, and rollout error.
7. Builds a constrained linear MPC problem with quadratic tracking cost.
8. Simulates closed-loop reference tracking and exports artifacts.

## Data Schema

Each row represents one sampled time step. Rows must be ordered or sortable by
episode and time.

| Role | Required | Example | Notes |
| --- | --- | --- | --- |
| Episode | Yes | `episode` | Trajectory/run identifier. |
| Time | Yes | `t` | Seconds or monotonically increasing sample index. |
| State | Yes | `x_pos`, `x_vel` | Current model state `x[k]`; one or more columns. |
| Input | Yes | `u_force` | Control input `u[k]`; one or more columns. |
| Output | No | `y_pos`, `y_vel` | Measured outputs for reporting or validation. |
| Reference | No | `r_pos`, `r_vel` | Tracking reference used by simulation/MPC. |

The YAML config declares which physical columns fill each role:

```yaml
data:
  path: examples/double_integrator/data.csv
  format: csv
  episode_column: episode
  time_column: t
  sample_time: 0.1
  state_columns: [x_pos, x_vel]
  input_columns: [u_force]
  output_columns: [y_pos, y_vel]
  reference_columns: [r_pos, r_vel]
```

Expected data rules:

- Each episode must contain at least two samples.
- State and input columns must be numeric and finite after preprocessing.
- `sample_time` should match the logged data spacing.
- Missing required columns are treated as schema errors.
- Duplicate `(episode, time)` rows should be removed before fitting.

## Command Examples

Fit the model and write model/metric artifacts:

```bash
data2mpc fit examples/double_integrator/config.yaml
```

Validate an existing model against the validation split:

```bash
data2mpc validate examples/double_integrator/config.yaml \
  --model artifacts/double_integrator/model.json
```

Build the MPC controller artifact:

```bash
data2mpc build-controller examples/double_integrator/config.yaml \
  --model artifacts/double_integrator/model.json
```

Run closed-loop simulation:

```bash
data2mpc simulate examples/double_integrator/config.yaml \
  --controller artifacts/double_integrator/controller.json
```

Export a Markdown or HTML report:

```bash
data2mpc export-report examples/double_integrator/config.yaml \
  --format html
```

## Configuration Overview

A typical configuration contains these sections:

| Section | Purpose |
| --- | --- |
| `data` | Input file format, column mapping, and sample time. |
| `split` | Train/validation policy and random seed. |
| `preprocess` | Sorting, duplicate-time handling, missing/finite checks, and optional rolling-window smoothing. |
| `identification` | Model family, OLS/Ridge method, and regularization. |
| `mpc` | Horizon, objective weights, constraints, and solver selection/settings. |
| `simulation` | Initial state, reference policy, step count, and logging. |
| `artifacts` | Output directory and artifact filenames. |

See
[`examples/double_integrator/config.yaml`](examples/double_integrator/config.yaml)
for a complete runnable config.

## Artifacts

By default, examples write outputs under `artifacts/<example-name>/`.

| Artifact | Produced By | Description |
| --- | --- | --- |
| `model.json` | `fit` | Fitted `A`, `B`, `c`, feature metadata, preprocessing metadata. |
| `metrics.json` | `fit`, `validate` | Fit quality, validation scores, residual summaries. |
| `controller.json` | `build-controller` | MPC horizon, weights, constraints, solver settings, model reference. |
| `simulation.parquet` | `simulate` | Closed-loop state, input, reference, solver status, and cost per step. Parquet output uses the main `pyarrow` dependency; set `simulation_path` to `.csv` if CSV output is preferred. |
| `solver_log.jsonl` | `simulate` | Solver status, iterations, solve time, and diagnostics per MPC step. |
| `report.md` / `report.html` | `export-report` | Reproducibility summary with configuration, metrics, and plots. |

Generated artifacts should not contain credentials or hardware connection
details. Keep raw proprietary plant data outside public examples unless it has
been reviewed and anonymized.

## Safety Boundaries

Data2MPC is an offline modeling and simulation tool. A fitted controller from
this project must not be connected directly to hardware without independent
engineering review, plant-specific interlocks, runtime monitoring, and a tested
fallback controller.

The project does not claim closed-loop stability, constraint satisfaction under
model mismatch, real-time deadlines, cyber-physical safety, or regulatory
compliance. Treat all generated models and controllers as research artifacts
until validated in the target environment.

Data2MPC deliberately excludes:

- Direct PLC, robot, drive, DAQ, fieldbus, serial, or OPC UA control.
- Real-time scheduling and deterministic deployment.
- Nonlinear MPC, moving-horizon estimation, and safety proofs.
- Automatic tuning that bypasses user review.
- Cloud upload or telemetry.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
```

The GitHub Actions workflow runs Ruff and pytest on Python 3.11 and 3.12.

## Roadmap

- Stabilize the YAML schema and publish JSON Schema validation.
- Add richer validation plots and residual diagnostics.
- Support multiple linear model candidates with model selection reports.
- Add robust Parquet round-trips for large experiment logs.
- Improve warm-started OSQP simulation diagnostics and expose more solver settings.
- Export MPCViz-compatible logs for controller debugging.
- Add reproducible benchmark datasets beyond the double integrator.
- Document package APIs once the CLI contract is stable.

## License

MIT. See [`LICENSE`](LICENSE).
