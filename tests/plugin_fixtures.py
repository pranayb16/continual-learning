import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loaders():
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    targets = torch.tensor([0, 1, 0, 1])
    dataset = TensorDataset(inputs, targets)
    train_loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(13),
    )
    evaluation_loader = DataLoader(dataset, batch_size=2)
    return train_loader, evaluation_loader


def make_model():
    return torch.nn.Linear(2, 2)
