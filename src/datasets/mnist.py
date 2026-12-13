"""Reproducible, stratified MNIST data loading."""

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
        exact = counts * (size / len(labels))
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


def get_mnist_loaders(
    data_dir,
    batch_size,
    train_size,
    validation_size,
    sampling_seed,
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
    if type(sampling_seed) is not int or type(loader_seed) is not int:
        raise ValueError("sampling_seed and loader_seed must be integers")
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
    train_indices, validation_indices = _stratified_indices(
        training_data.targets, (train_size, validation_size), sampling_seed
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
            "sampling_seed": sampling_seed,
            "class_count": len(torch.unique(training_data.targets)),
        },
        indices={"train": train_indices, "validation": validation_indices},
    )
