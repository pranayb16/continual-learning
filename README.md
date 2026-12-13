# Continual-learning experiment foundation

This repository currently provides a configuration-driven ResNet-18/MNIST training
foundation. The training pipeline is intentionally model- and dataset-agnostic; future
continual-learning algorithms are outside the current setup.

## Architecture

- `configs/base.yaml` contains common component and runtime settings.
- `configs/environments/*.yaml` inherit the base and override environment-specific values.
- `src/components.py` constructs datasets, models, losses, optimizers, and schedulers from
  dotted targets, so adding a component does not change the runner.
- `src/datasets/` owns reproducible dataset preparation. MNIST uses stratified,
  non-overlapping train/validation samples and keeps its official test split separate.
- `src/training.py` contains only the model-agnostic epoch and training loops.
- `src/runtime.py` owns random seeding, CPU/MPS/CUDA selection, and runtime metadata.
- `src/storage.py` owns run artifacts and checkpoints.
- `src/tracking.py` hides MLflow behind a small tracking interface.
- `scripts/run_experiment.py` composes those interfaces; it does not contain a
  model- or dataset-specific branch.
- `scripts/evaluate.py` loads a completed run and evaluates its stored model on the
  official test split without retraining.

Previously, the single runner also implemented configuration validation, device
selection, training, MLflow calls, artifact storage, and checkpointing. MNIST limits
were unstratified, train/test were the only splits, CUDA/CPU were the only devices,
and checkpoints could not resume. Those responsibilities are now separated.

## Install

Use Python 3.11 or 3.12, then install the shared dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

All configured relative paths are resolved after the runner moves to the repository
root, so the same checkout works locally, in Colab, or on a cloud GPU machine.

## Configuration hierarchy

The `extends` key performs a recursive mapping merge:

```text
configs/base.yaml
├── environments/development.yaml  (1,000 train, 1,000 validation, 3 epochs, batch 32)
├── environments/exploration.yaml  (5,000 train, 1,000 validation, 5 epochs)
└── environments/research.yaml     (55,000 train, 5,000 validation)
```

Exploration inherits the configurable batch size from the base. Research inherits its
configurable epoch count, batch size, and seed from the base. Change those values in a
profile when a research run needs different settings; training code never changes.
`configs/experiment.yaml` remains a backward-compatible alias for development.

The loader validates required components, training/checkpoint settings, tracking
settings, metrics, and device values before creating a run. Component-specific input
checks stay with the component (for example, MNIST validates split sizes).

## Run an environment

```bash
python scripts/run_experiment.py --config configs/environments/development.yaml
python scripts/run_experiment.py --config configs/environments/exploration.yaml
python scripts/run_experiment.py --config configs/environments/research.yaml
```

`compute.device` accepts `auto`, `cpu`, `mps`, or `cuda`. Automatic selection prefers
CUDA, then Apple MPS, then CPU. Development defaults are suitable for a MacBook Air M2.

Each execution receives a unique ID and writes under `outputs/runs/<run_id>/`:

- resolved `config.yaml` and `dataset.json` (including sampled indices);
- `history.csv` with train/validation metrics, learning rate, and epoch duration;
- `checkpoint.pt`, `model.pt`, and best-validation `model_best.pt`;
- `results.json`, `summary.json`, and `run.log` with status, durations, architecture,
  parameter count, runtime/software/hardware information, memory, and MLflow run ID.

MLflow uses the repository-local SQLite store at `outputs/mlflow.db` and artifact root
at `outputs/mlruns`. Disable it only through `tracking.enabled` in configuration.
Interrupted runs retain partial artifacts and a `FAILED` status.

Resume an interrupted run after increasing its configured epoch count:

```bash
python scripts/run_experiment.py \
  --config configs/environments/development.yaml \
  --resume <run_id>
```

Dataset, model, optimizer, scheduler, metric, and seed changes are rejected during
resume because they would invalidate reproducibility.

## Final test evaluation

Training selects checkpoints using validation data and never evaluates the official
MNIST test split. Evaluate a saved model separately:

```bash
python scripts/evaluate.py <run_id>
```

The command prints test loss/accuracy and appends the result to
`outputs/runs/<run_id>/evaluations.json`.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover environment inheritance, validation errors, deterministic balanced
stratified sampling, complete run artifacts, dependency injection through external
components, and checkpoint resumption.

## Current limitations

- The environment profiles intentionally cover MNIST and the existing ResNet-18 only.
- Full development execution downloads MNIST and requires the dependencies above.
- MPS training is supported, but deterministic numerical results can still differ
  slightly across PyTorch backends.
- No hyperparameter search, multi-model orchestration, continual-learning method,
  cross-validation, or cloud provisioning is included.
