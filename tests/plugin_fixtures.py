import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loaders():
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    targets = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    return loader, loader


def make_model():
    return torch.nn.Linear(2, 2)
