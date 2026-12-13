"""Dataset interfaces shared by training and evaluation."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DatasetBundle:
    train_loader: Any
    validation_loader: Any
    test_loader: Any
    metadata: dict = field(default_factory=dict)
    indices: dict = field(default_factory=dict)


def normalize_bundle(value) -> DatasetBundle:
    """Accept the bundle interface and legacy two-loader plugins."""
    if isinstance(value, DatasetBundle):
        return value
    if isinstance(value, tuple) and len(value) == 2:
        train_loader, evaluation_loader = value
        return DatasetBundle(train_loader, evaluation_loader, evaluation_loader)
    if isinstance(value, tuple) and len(value) == 3:
        return DatasetBundle(*value)
    raise TypeError("Dataset factory must return DatasetBundle or two/three loaders")

