# Double Integrator Example

This example generates synthetic trajectories for a discrete double integrator:

```text
position[k+1] = position[k] + dt * velocity[k] + 0.5 * dt^2 * force[k]
velocity[k+1] = velocity[k] + dt * force[k]
```

The dataset includes multiple episodes with bounded exploratory inputs and
piecewise-constant position references. It is intended to exercise the complete
Data2MPC MVP flow: fit a linear affine model, validate it, build an OSQP-backed
linear MPC controller, simulate closed-loop tracking, and export a report.

## Generate Data

From the repository root:

```bash
python examples/double_integrator/generate_data.py \
  --episodes 12 \
  --steps 160 \
  --dt 0.1 \
  --out examples/double_integrator/data.csv
```

The generated CSV columns are:

| Column | Meaning |
| --- | --- |
| `episode` | Episode identifier. |
| `t` | Time in seconds. |
| `x_pos`, `x_vel` | True state used for model fitting. |
| `u_force` | Bounded control input. |
| `y_pos`, `y_vel` | Noisy measured outputs. |
| `r_pos`, `r_vel` | Reference trajectory. |

## Run Data2MPC

```bash
data2mpc fit examples/double_integrator/config.yaml
data2mpc validate examples/double_integrator/config.yaml
data2mpc build-controller examples/double_integrator/config.yaml
data2mpc simulate examples/double_integrator/config.yaml
data2mpc export-report examples/double_integrator/config.yaml
```

Expected artifacts:

- `artifacts/double_integrator/model.json`
- `artifacts/double_integrator/metrics.json`
- `artifacts/double_integrator/controller.json`
- `artifacts/double_integrator/simulation.parquet`
- `artifacts/double_integrator/solver_log.jsonl`
- `artifacts/double_integrator/report.md`

The true dynamics are linear, so a correctly implemented identifier should
recover a low validation error when the generated data is used with the default
configuration.
