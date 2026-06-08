# Examples

This directory contains small, reproducible examples for Data2MPC. Examples are
designed to run offline and to generate their own data so that the repository
does not need to ship large logs.

## Available Examples

| Example | Description |
| --- | --- |
| [`double_integrator`](double_integrator/) | Synthetic position/velocity system with one bounded force input. |

## Running an Example

From the repository root:

```bash
python examples/double_integrator/generate_data.py \
  --out examples/double_integrator/data.csv

data2mpc fit examples/double_integrator/config.yaml
data2mpc validate examples/double_integrator/config.yaml
data2mpc build-controller examples/double_integrator/config.yaml
data2mpc simulate examples/double_integrator/config.yaml
data2mpc export-report examples/double_integrator/config.yaml
```

Example outputs are written under `artifacts/<example-name>/` unless the
configuration overrides `artifacts.output_dir`.

## Data Policy

Keep examples deterministic, small, and safe to publish. Do not commit raw
industrial plant data, credentials, hardware addresses, operator names, or
anything that cannot be shared in a public GitHub repository.
