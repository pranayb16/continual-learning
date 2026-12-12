import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


def get_mnist_loaders(
    data_dir="data/raw",
    batch_size=64,
    train_limit=None,
    test_limit=None,
    seed=42,
):

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for name, limit in (("train_limit", train_limit), ("test_limit", test_limit)):
        if limit is not None and limit < 1:
            raise ValueError(f"{name} must be positive")

    transform = transforms.Compose([
        transforms.ToTensor(),

        transforms.Normalize(
            (0.1307,),
            (0.3081,)
        )
    ])

    # Training dataset
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    # Testing dataset
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator().manual_seed(seed)
    if train_limit is not None:
        indices = torch.randperm(len(train_dataset), generator=generator)[:train_limit]
        train_dataset = Subset(train_dataset, indices.tolist())
    if test_limit is not None:
        indices = torch.randperm(len(test_dataset), generator=generator)[:test_limit]
        test_dataset = Subset(test_dataset, indices.tolist())

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader
