"""Dotted-target component factory used by runners and evaluators."""

from __future__ import annotations

import importlib


def resolve_target(path: str):
    try:
        module_name, symbol = path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), symbol)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot import target {path!r}") from exc


def build(spec: dict, *args, **injected):
    if not isinstance(spec, dict) or not isinstance(spec.get("target"), str):
        raise ValueError("Component must have a target import path")
    parameters = spec.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError(f"Parameters for {spec['target']} must be a mapping")
    return resolve_target(spec["target"])(*args, **parameters, **injected)

