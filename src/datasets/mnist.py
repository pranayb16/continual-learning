"""Reproducible MNIST data loading."""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.datasets.base import DatasetBundle
from src.datasets.sampling import class_counts, sample_indices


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
    train_indices, validation_indices = sample_indices(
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
            "train_class_counts": class_counts(training_data.targets, train_indices),
            "validation_class_counts": class_counts(
                training_data.targets, validation_indices
            ),
        },
        indices={"train": train_indices, "validation": validation_indices},
    )
