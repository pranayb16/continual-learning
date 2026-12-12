"""Run a configurable supervised-learning experiment.

Usage: python scripts/run_experiment.py --config configs/experiment.yaml
"""

import argparse
import csv
import importlib
import json
import logging
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def resolve_target(path):
    """Load a class or function named by a dotted Python import path."""
    try:
        module_name, symbol = path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), symbol)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot import target {path!r}") from exc


def build(spec, *args):
    if not isinstance(spec, dict) or not isinstance(spec.get("target"), str):
        raise ValueError("Component must have a target import path")
    parameters = spec.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError(f"Parameters for {spec['target']} must be a mapping")
    return resolve_target(spec["target"])(*args, **parameters)


def load_config(path):
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("experiment"), dict):
        raise ValueError("Configuration must contain an experiment mapping")
    config = document["experiment"]
    for key in ("dataset", "model", "loss", "optimizer"):
        spec = config.get(key)
        if not isinstance(spec, dict) or not isinstance(spec.get("target"), str):
            raise ValueError(f"experiment.{key}.target is required")
    training = config.get("training")
    if not isinstance(training, dict) or type(training.get("epochs")) is not int or training["epochs"] < 1:
        raise ValueError("experiment.training.epochs must be a positive integer")
    metrics = config.get("metrics", {})
    if not isinstance(metrics, dict) or not all(isinstance(v, str) for v in metrics.values()):
        raise ValueError("experiment.metrics must map names to import paths")
    return config


def configure_logger(path):
    logger = logging.getLogger("experiment")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if name not in ("cpu", "cuda"):
        raise ValueError("compute.device must be auto, cpu, or cuda")
    return torch.device(name)


def run_epoch(model, loader, criterion, metrics, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, **{name: 0.0 for name in metrics}}
    count = 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = targets.size(0)
            totals["loss"] += loss.detach().item() * batch_size
            for name, metric in metrics.items():
                value = metric(outputs.detach(), targets)
                totals[name] += float(value) * batch_size
            count += batch_size
    if count == 0:
        raise ValueError("Dataset loader produced no samples")
    return {name: value / count for name, value in totals.items()}


def start_tracking(config, run_id):
    tracking = config.get("tracking", {})
    if not tracking.get("enabled", False):
        return None
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow tracking is enabled; install requirements.txt first") from exc

    if tracking.get("uri"):
        mlflow.set_tracking_uri(tracking["uri"])
    else:
        database = (ROOT / tracking.get("database", "outputs/mlflow.db")).resolve()
        database.parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{database}")
    mlflow.set_experiment(tracking.get("experiment_name", config.get("id", "experiment")))
    mlflow.start_run(run_name=run_id)
    return mlflow


def tracking_params(config, device, seed, train_samples, test_samples):
    """Collect searchable run settings for the MLflow Parameters tab."""
    params = {
        "experiment.id": config.get("id", "experiment"),
        "training.epochs": config["training"]["epochs"],
        "training.random_seed": seed,
        "compute.device": str(device),
        "train_samples": train_samples,
        "test_samples": test_samples,
    }
    for component in ("dataset", "model", "loss", "optimizer"):
        spec = config[component]
        params[f"{component}.target"] = spec["target"]
        for name, value in spec.get("parameters", {}).items():
            params[f"{component}.{name}"] = value
    return {key: str(value) if isinstance(value, (str, int, float, bool)) else json.dumps(value)
            for key, value in params.items()}


def main():
    parser = argparse.ArgumentParser(description="Run a configured supervised-learning experiment")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    if not config_path.is_file():
        parser.error(f"Configuration not found: {config_path}")
    config = load_config(config_path)

    # Relative component paths (such as MNIST's data_dir) are rooted at the project.
    os.chdir(ROOT)
    output_root = ROOT / config.get("output_dir", "outputs/runs")
    run_id = f"{config.get('id', 'experiment')}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")
    logger = configure_logger(run_dir / "run.log")
    tracker = None
    failed = False
    started = time.perf_counter()

    try:
        tracker = start_tracking(config, run_id)
        seed = config["training"].get("random_seed", 42)
        if type(seed) is not int:
            raise ValueError("training.random_seed must be an integer")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        device = choose_device((config.get("compute") or {}).get("device", "auto"))
        logger.info("Run directory: %s", run_dir)
        logger.info("Device: %s; seed: %s", device, seed)

        train_loader, test_loader = build(config["dataset"])
        logger.info("Samples: train=%s test=%s", len(train_loader.dataset), len(test_loader.dataset))
        model = build(config["model"]).to(device)
        criterion = build(config["loss"])
        optimizer = build(config["optimizer"], model.parameters())
        metrics = {name: resolve_target(path) for name, path in config.get("metrics", {}).items()}
        if tracker:
            tracker.log_params(tracking_params(config, device, seed,
                                               len(train_loader.dataset), len(test_loader.dataset)))
            logger.info("MLflow experiment: %s; tracking URI: %s",
                        config.get("tracking", {}).get("experiment_name", config.get("id", "experiment")),
                        tracker.get_tracking_uri())
        fieldnames = ["epoch"] + [f"{split}_{name}" for split in ("train", "test") for name in ("loss", *metrics)]
        with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for epoch in range(1, config["training"]["epochs"] + 1):
                train = run_epoch(model, train_loader, criterion, metrics, device, optimizer)
                test = run_epoch(model, test_loader, criterion, metrics, device)
                row = {"epoch": epoch, **{f"train_{k}": v for k, v in train.items()},
                       **{f"test_{k}": v for k, v in test.items()}}
                writer.writerow(row)
                stream.flush()
                if tracker:
                    tracker.log_metrics({key: value for key, value in row.items() if key != "epoch"}, step=epoch)
                    logger.info("Epoch %s/%s logged to MLflow", epoch, config["training"]["epochs"])
                else:
                    logger.info("Epoch %s/%s: %s", epoch, config["training"]["epochs"],
                                ", ".join(f"{key}={value:.4f}" for key, value in row.items() if key != "epoch"))

        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": config["training"]["epochs"], "config": config}, run_dir / "checkpoint.pt")
        summary = {"run_id": run_id, "device": str(device), "seed": seed,
                   "train_samples": len(train_loader.dataset), "test_samples": len(test_loader.dataset),
                   "epochs": config["training"]["epochs"], "duration_seconds": time.perf_counter() - started,
                   "final_metrics": row}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        logger.info("Completed. Metrics, checkpoint, and summary saved in %s", run_dir)
        if tracker:
            tracker.log_metric("duration_seconds", summary["duration_seconds"])
            tracker.log_artifacts(str(run_dir))
    except Exception:
        failed = True
        logger.exception("Experiment failed; see %s", run_dir / "run.log")
        if tracker:
            try:
                tracker.log_artifacts(str(run_dir))
            except Exception:
                logger.exception("Could not upload partial run artifacts to MLflow")
        raise
    finally:
        if tracker and tracker.active_run():
            tracker.end_run(status="FAILED" if failed else "FINISHED")


if __name__ == "__main__":
    main()
