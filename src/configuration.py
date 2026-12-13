"""Configuration loading, inheritance, and validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def _merge(base: dict, override: dict) -> dict:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            previous_target = merged[key].get("target")
            replacement_target = value.get("target")
            if (
                isinstance(previous_target, str)
                and isinstance(replacement_target, str)
                and replacement_target != previous_target
            ):
                merged[key] = deepcopy(value)
            else:
                merged[key] = _merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _read(path: Path, chain: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in chain:
        raise ValueError(f"Circular configuration inheritance: {path}")
    if not path.is_file():
        raise ValueError(f"Configuration not found: {path}")
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    if not isinstance(document, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    parent = document.pop("extends", None)
    if parent is None:
        return document
    if not isinstance(parent, str):
        raise ValueError("extends must be a relative configuration path")
    return _merge(_read(path.parent / parent, (*chain, path)), document)


def _positive_integer(value, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _non_negative_integer(value, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain an experiment mapping")
    for name in ("id", "environment"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f"experiment.{name} must be a non-empty string")
    for name in ("storage", "tracking", "dataset", "model", "loss", "optimizer"):
        component = config.get(name)
        if not isinstance(component, dict) or not isinstance(component.get("target"), str):
            raise ValueError(f"experiment.{name}.target is required")
        if not isinstance(component.get("parameters", {}), dict):
            raise ValueError(f"experiment.{name}.parameters must be a mapping")
    training = config.get("training")
    if not isinstance(training, dict):
        raise ValueError("experiment.training must be a mapping")
    _positive_integer(training.get("epochs"), "experiment.training.epochs")
    _non_negative_integer(training.get("random_seed"), "experiment.training.random_seed")
    if not isinstance(training.get("deterministic"), bool):
        raise ValueError("experiment.training.deterministic must be boolean")
    checkpoint = training.get("checkpoint")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("enabled"), bool):
        raise ValueError("experiment.training.checkpoint.enabled must be boolean")
    _positive_integer(checkpoint.get("every_epochs"), "experiment.training.checkpoint.every_epochs")
    if not isinstance(checkpoint.get("monitor"), str) or not checkpoint["monitor"]:
        raise ValueError("experiment.training.checkpoint.monitor is required")
    if checkpoint.get("mode") not in {"min", "max"}:
        raise ValueError("experiment.training.checkpoint.mode must be min or max")
    scheduler = config.get("scheduler")
    if scheduler is not None and (
        not isinstance(scheduler, dict) or not isinstance(scheduler.get("target"), str)
    ):
        raise ValueError("experiment.scheduler.target must be an import path")
    analysis = config.get("analysis")
    if analysis is not None and (
        not isinstance(analysis, dict) or not isinstance(analysis.get("target"), str)
    ):
        raise ValueError("experiment.analysis.target must be an import path")
    metrics = config.get("metrics", {})
    if not isinstance(metrics, dict) or not metrics or not all(
        isinstance(name, str) and isinstance(target, str) for name, target in metrics.items()
    ):
        raise ValueError("experiment.metrics must map names to import paths")
    device = (config.get("compute") or {}).get("device")
    if device not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("experiment.compute.device must be auto, cpu, mps, or cuda")


def load_config(path: Path) -> dict:
    document = _read(path)
    experiment = document.get("experiment")
    validate_config(experiment)
    return experiment

