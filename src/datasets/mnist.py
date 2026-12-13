"""Reproducible MNIST data loading with configurable sampling."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.datasets.base import DatasetBundle


def _stratified_indices(targets, sizes, seed):
    labels = np.asarray(targets)
    classes, counts = np.unique(labels, return_counts=True)
    if sum(sizes) > len(labels):
        raise ValueError(f"Requested {sum(sizes)} samples from {len(labels)} available")
    generator = np.random.default_rng(seed)
    class_indices = {
        int(label): generator.permutation(np.flatnonzero(labels == label)).tolist()
        for label in classes
    }
    offsets = {int(label): 0 for label in classes}
    splits = []
    for size in sizes:
        remaining_counts = np.asarray(
            [count - offsets[int(label)] for label, count in zip(classes, counts)]
        )
        exact = remaining_counts * (size / int(remaining_counts.sum()))
        quotas = np.floor(exact).astype(int)
        remainder = size - int(quotas.sum())
        order = np.argsort(-(exact - quotas), kind="stable")
        for position in order[:remainder]:
            quotas[position] += 1
        selected = []
        for label, quota in zip(classes, quotas):
            label = int(label)
            start = offsets[label]
            stop = start + int(quota)
            if stop > len(class_indices[label]):
                raise ValueError("Requested split cannot preserve class proportions")
            selected.extend(class_indices[label][start:stop])
            offsets[label] = stop
        generator.shuffle(selected)
        splits.append(selected)
    return splits


def _balanced_indices(targets, sizes, seed):
    labels = np.asarray(targets)
    classes = np.unique(labels)
    if sum(sizes) > len(labels):
        raise ValueError(f"Requested {sum(sizes)} samples from {len(labels)} available")
    generator = np.random.default_rng(seed)
    class_indices = {
        int(label): generator.permutation(np.flatnonzero(labels == label)).tolist()
        for label in classes
    }
    offsets = {int(label): 0 for label in classes}
    splits = []
    for size in sizes:
        base, remainder = divmod(size, len(classes))
        quotas = {int(label): base for label in classes}
        for label in generator.permutation(classes)[:remainder]:
            quotas[int(label)] += 1
        selected = []
        for label in classes:
            label = int(label)
            start = offsets[label]
            stop = start + quotas[label]
            if stop > len(class_indices[label]):
                raise ValueError(
                    "Balanced sampling requested more examples than a class contains"
                )
            selected.extend(class_indices[label][start:stop])
            offsets[label] = stop
        generator.shuffle(selected)
        splits.append(selected)
    return splits


def _random_indices(targets, sizes, seed):
    if sum(sizes) > len(targets):
        raise ValueError(f"Requested {sum(sizes)} samples from {len(targets)} available")
    shuffled = np.random.default_rng(seed).permutation(len(targets))
    splits = []
    offset = 0
    for size in sizes:
        splits.append(shuffled[offset:offset + size].tolist())
        offset += size
    return splits


def _sample_indices(targets, sizes, sampling):
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    strategy = sampling.get("strategy")
    seed = sampling.get("seed")
    if type(seed) is not int:
        raise ValueError("sampling.seed must be an integer")
    strategies = {
        "balanced": _balanced_indices,
        "stratified": _stratified_indices,
        "random": _random_indices,
    }
    if strategy not in strategies:
        raise ValueError("sampling.strategy must be balanced, stratified, or random")
    return strategies[strategy](targets, sizes, seed)


def get_mnist_loaders(
    data_dir,
    batch_size,
    train_size,
    validation_size,
    sampling,
    loader_seed,
    num_workers,
    download,
    normalization_mean,
    normalization_std,
):
    for name, value in (
        ("batch_size", batch_size),
        ("train_size", train_size),
        ("validation_size", validation_size),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    if type(loader_seed) is not int:
        raise ValueError("loader_seed must be an integer")
    if not isinstance(download, bool):
        raise ValueError("download must be boolean")
    if len(normalization_mean) != 1 or len(normalization_std) != 1:
        raise ValueError("MNIST normalization requires one mean and one standard deviation")
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(normalization_mean, normalization_std)]
    )
    training_data = datasets.MNIST(
        root=data_dir, train=True, download=download, transform=transform
    )
    test_data = datasets.MNIST(
        root=data_dir, train=False, download=download, transform=transform
    )
    if train_size + validation_size > len(training_data):
        raise ValueError(
            "MNIST train and validation sizes cannot exceed the available training data"
        )
    train_indices, validation_indices = _sample_indices(
        training_data.targets, (train_size, validation_size), sampling
    )
    train_data = Subset(training_data, train_indices)
    validation_data = Subset(training_data, validation_indices)
    common = {"batch_size": batch_size, "num_workers": num_workers}
    train_loader = DataLoader(
        train_data,
        shuffle=True,
        generator=torch.Generator().manual_seed(loader_seed),
        **common,
    )
    validation_loader = DataLoader(validation_data, shuffle=False, **common)
    test_loader = DataLoader(test_data, shuffle=False, **common)
    return DatasetBundle(
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        metadata={
            "name": "mnist",
            "train_samples": len(train_data),
            "validation_samples": len(validation_data),
            "test_samples": len(test_data),
            "sampling": sampling,
            "class_count": len(torch.unique(training_data.targets)),
            "train_class_counts": _class_counts(training_data.targets, train_indices),
            "validation_class_counts": _class_counts(
                training_data.targets, validation_indices
            ),
        },
        indices={"train": train_indices, "validation": validation_indices},
    )


def _class_counts(targets, indices):
    labels, counts = np.unique(np.asarray(targets)[indices], return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(labels, counts)}
