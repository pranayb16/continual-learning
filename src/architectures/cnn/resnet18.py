import torch
import torch.nn as nn
from torchvision.models import resnet18


class ResNet18(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        # Initialize ResNet-18 from scratch
        self.model = resnet18(weights=None)

        # MNIST has 1 input channel instead of 3
        self.model.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        # Remove max pooling for small 28x28 images
        self.model.maxpool = nn.Identity()

        # Replace final classification layer
        self.model.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.model(x)