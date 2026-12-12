# Experiment Outputs

Each invocation of `scripts/run_experiment.py` creates a unique directory in
`runs/`. Each run contains:

- `config.yaml`: the exact configuration used
- `run.log`: timestamps, progress, and any errors
- `metrics.csv`: one row of training and test metrics per epoch
- `summary.json`: final metrics and run metadata
- `checkpoint.pt`: model and optimizer state for the final epoch

The `runs/` directory is ignored by Git. Copy important results elsewhere for
long-term storage.
