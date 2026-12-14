# Continual-learning experiment foundation

This repository currently provides a configuration-driven ResNet-18/MNIST training
foundation. The training pipeline is intentionally model- and dataset-agnostic; future
continual-learning algorithms are outside the current setup.

## Architecture

- `configs/base.yaml` contains common component and runtime settings.
- `configs/environments/*.yaml` inherit the base and override environment-specific values.
- `src/components.py` constructs storage, tracking, datasets, models, losses, optimizers,
  and schedulers from dotted targets, so replacing an implementation does not change
  the runner.
- `src/datasets/` owns reproducible dataset preparation. MNIST supports exact balanced,
  proportional stratified, and random non-overlapping sampling while keeping its
  official test split separate. Sampling algorithms live in dataset-agnostic
  `src/datasets/sampling.py`.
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

Use Python 3.12 and the hash-verified lock file for reproducible runs:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
```

`requirements.txt` lists the direct dependencies used to regenerate the lock;
`requirements.lock` fixes every transitive version and distribution hash.

All configured relative paths are resolved after the runner moves to the repository
root, so the same checkout works locally, in Colab, or on a cloud GPU machine.

## Configuration hierarchy

### Conventional reference runs

`configs/experiments/conventional_training.yaml` schedules four 20-epoch research
runs in order: R001/R002 use AdamW with batch 32 and no scheduler; R003/R004 use
AdamW with batch 64 and cosine annealing (`T_max: 20`). Each configuration uses
seeds 42 and 44. All four share the same stratified 55,000/5,000 split so the
seed comparison changes initialization and training order, not the examples.

From the repository root, with a GPU Python environment selected, run:

```bash
python scripts/run_exploration.py --config configs/experiments/conventional_training.yaml --dry-run
python scripts/run_exploration.py --config configs/experiments/conventional_training.yaml
```

In a Colab-kernel notebook cell, use
`!python scripts/run_exploration.py --config configs/experiments/conventional_training.yaml`
after changing to the repository directory. The sweep skips completed runs when
restarted and stops on the first failed run. Its plan and status report are under
`outputs/sweeps/mnist_resnet18_conventional_v1/`; lightweight run results are
published under `experiments/`.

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

Development and exploration use `sampling.strategy: balanced`, producing exactly 100
and 500 training examples per digit respectively. Research uses proportional
`stratified` sampling because an exact 5,500-per-digit training split is impossible for
the naturally imbalanced MNIST training set. `random` sampling is also available.

The deliberate baseline is AdamW with learning rate `0.001`, weight decay `0.0001`,
batch size `32`, no scheduler, and seed `42`. ResNet input channels, stem convolution,
initial pooling, global pooling, and class count are all declared in `base.yaml`; the
classifier input width is derived from the constructed backbone. Weight initialization
is also configured (`kaiming_normal`, `kaiming_uniform`, `xavier_uniform`, or
`pytorch_default`) independently for feature layers and the classifier.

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
  parameter count, runtime/software/hardware information, memory, Git commit/dirty
  status, and MLflow run ID.

After a run completes, a lightweight copy is also published to
`experiments/<run_id>/`. This Git-trackable catalog includes configuration, dataset
summary, history, results, logs, evaluations, analysis JSON, and confusion matrices.
It excludes checkpoints, model weights, optimizer state, dataset indices, `mlflow.db`,
and duplicated MLflow artifacts.

Commit catalog entries to share results across local clones, Codespaces, and Colab:

```bash
git add experiments/
git commit -m "record experiment results"
git push
```

Export an existing local run with:

```bash
python scripts/export_experiment.py <run-id>
```

Checkpoint and model replacements are atomic: an interruption cannot replace a valid
file with a partially written one. The final `model.pt` is always saved. When
checkpointing is enabled, the latest checkpoint is also always refreshed at the end,
even when `every_epochs` is larger than the run; when disabled, neither
`checkpoint.pt` nor `model_best.pt` is created.

MLflow uses the repository-local SQLite store at `outputs/mlflow.db` and artifact root
at `outputs/mlruns`. Both tracking and storage are configured as dotted component
targets; switching to another implementation requires configuration plus the new
implementation, not a runner edit. Use `src.tracking.NullTracker` when tracking is not
required.
Interrupted runs retain partial artifacts and a `FAILED` status.

## Model analysis and diagnostics

The `analysis` component in `configs/base.yaml` controls optional per-epoch
instrumentation. The default development configuration records:

- class-wise accuracy, precision, recall, and F1 for training and validation;
- macro precision, recall, and F1;
- training and validation confusion matrices;
- layer-wise weight and gradient distributions with histograms;
- per-layer and global gradient norms;
- configured activation distributions;
- absolute and relative weight drift from initialization;
- input/output/delta statistics for each residual block;
- Apple MPS current and driver memory peaks when training on MPS.

Scalar summaries are appended to `history.csv` and logged directly as MLflow metrics.
Detailed data is written under `analysis/epoch_NNNN/analysis.json`, with separate
confusion-matrix CSV files, and uploaded as MLflow artifacts. Histogram sample size,
bin count, activation module types, and every analysis family are independently
configurable. Sampling is deterministic and does not consume training RNG state.

Resume an interrupted run after increasing its configured epoch count:

```bash
python scripts/run_experiment.py \
  --config configs/environments/development.yaml \
  --resume <run_id>
```

Only `training.epochs` may change during resume. Compatibility is checked before the
stored config or dataset artifacts are written. Checkpoints restore Python, NumPy,
PyTorch, CUDA or Apple MPS (when present), and training DataLoader generator states so
a resumed run matches an uninterrupted run.

## Final test evaluation

Training selects checkpoints using validation data and never evaluates the official
MNIST test split. Evaluate a saved model separately:

```bash
python scripts/evaluate.py <run_id>
```

Evaluation resolves the storage implementation through `configs/base.yaml`; it does
not construct a local run path. If a run uses another storage configuration, pass its
config without supplying any training settings:

```bash
python scripts/evaluate.py <run_id> --config path/to/storage-config.yaml
```

The command prints test loss/accuracy and appends the result to
`outputs/runs/<run_id>/evaluations.json`.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover environment inheritance, component-aware overrides, configurable ResNet
settings, all sampling strategies, exact class balance, complete artifacts, dependency
injection, safe incompatible-resume rejection, and exact uninterrupted-versus-resumed
model weights. They also cover atomic checkpoint failure, MPS RNG restoration,
checkpoint disabling, final-model/latest-checkpoint consistency, Git provenance, and
storage-driven evaluation.

## Current limitations

- The environment profiles intentionally cover MNIST and the existing ResNet-18 only.
- Full development execution downloads MNIST and requires the dependencies above.
- MPS training is supported, but deterministic numerical results can still differ
  slightly across PyTorch backends.
- No hyperparameter search, multi-model orchestration, continual-learning method,
  cross-validation, or cloud provisioning is included.
