# Experiment catalog

This directory contains lightweight, Git-trackable records of completed experiments.
Each run receives its own directory containing configuration, metrics, summaries,
analysis data, confusion matrices, and evaluation results.

The catalog intentionally excludes model weights, checkpoints, optimizer state,
dataset sample indices, the MLflow SQLite database, and MLflow artifact copies. Those
files are too large or unsafe to merge through ordinary Git.

New runs publish here automatically. To export an older local run:

```bash
python scripts/export_experiment.py <run-id>
```

Commit catalog entries normally so results are available in local clones, Codespaces,
and Colab:

```bash
git add experiments/
git commit -m "record experiment results"
git push
```
