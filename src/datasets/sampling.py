"""Dataset-agnostic, reproducible index sampling strategies."""

import numpy as np


def stratified_indices(targets, sizes, seed):
    labels = np.asarray(targets)
    classes, counts = np.unique(labels, return_counts=True)
    _validate_sizes(labels, sizes)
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


def balanced_indices(targets, sizes, seed):
    labels = np.asarray(targets)
    classes = np.unique(labels)
    _validate_sizes(labels, sizes)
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


def random_indices(targets, sizes, seed):
    _validate_sizes(targets, sizes)
    shuffled = np.random.default_rng(seed).permutation(len(targets))
    splits = []
    offset = 0
    for size in sizes:
        splits.append(shuffled[offset:offset + size].tolist())
        offset += size
    return splits


def sample_indices(targets, sizes, sampling):
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    strategy = sampling.get("strategy")
    seed = sampling.get("seed")
    if type(seed) is not int:
        raise ValueError("sampling.seed must be an integer")
    strategies = {
        "balanced": balanced_indices,
        "stratified": stratified_indices,
        "random": random_indices,
    }
    if strategy not in strategies:
        raise ValueError("sampling.strategy must be balanced, stratified, or random")
    return strategies[strategy](targets, sizes, seed)


def class_counts(targets, indices):
    labels, counts = np.unique(np.asarray(targets)[indices], return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(labels, counts)}


def _validate_sizes(targets, sizes):
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("Split sizes must be positive integers")
    if sum(sizes) > len(targets):
        raise ValueError(f"Requested {sum(sizes)} samples from {len(targets)} available")

