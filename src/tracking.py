"""Experiment tracking interface with MLflow and no-op implementations."""

import json


def flatten(values, prefix=""):
    flattened = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten(value, name))
        elif isinstance(value, (list, tuple)):
            flattened[name] = json.dumps(value)
        else:
            flattened[name] = str(value)
    return flattened


class NullTracker:
    run_id = None

    def __init__(self, run_name=None, repo_root=None):
        pass

    def log_params(self, values):
        pass

    def log_metrics(self, values, step=None):
        pass

    def log_artifacts(self, path):
        pass

    def close(self, status):
        pass


class MLflowTracker:
    def __init__(self, database, artifact_root, experiment_name, run_name, repo_root):
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError("MLflow tracking is enabled; install requirements.txt") from exc
        database = (repo_root / database).resolve()
        database.parent.mkdir(parents=True, exist_ok=True)
        artifact_root = (repo_root / artifact_root).resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{database}")
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            mlflow.create_experiment(
                experiment_name, artifact_location=artifact_root.as_uri()
            )
        mlflow.set_experiment(experiment_name)
        active = mlflow.start_run(run_name=run_name)
        self._mlflow = mlflow
        self.run_id = active.info.run_id

    def log_params(self, values):
        self._mlflow.log_params(flatten(values))

    def log_metrics(self, values, step=None):
        self._mlflow.log_metrics(values, step=step)

    def log_artifacts(self, path):
        self._mlflow.log_artifacts(str(path))

    def close(self, status):
        if self._mlflow.active_run():
            self._mlflow.end_run(status=status)

