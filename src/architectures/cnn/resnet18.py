import torch
import torch.nn as nn
from torchvision.models import resnet18


class ResNet18(nn.Module):

    def __init__(
        self,
        num_classes,
        input_channels,
        stem_out_channels,
        stem_kernel_size,
        stem_stride,
        stem_padding,
        stem_bias,
        initial_pooling,
        global_pooling,
        weight_initialization,
        classifier_initialization,
    ):
        super().__init__()
        self.model = resnet18(weights=None)
        expected_stem_channels = self.model.conv1.out_channels
        self.model.conv1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=stem_out_channels,
            kernel_size=stem_kernel_size,
            stride=stem_stride,
            padding=stem_padding,
            bias=stem_bias,
        )
        self.model.bn1 = nn.BatchNorm2d(stem_out_channels)
        if stem_out_channels != expected_stem_channels:
            first_block = self.model.layer1[0]
            block_channels = first_block.conv1.out_channels
            first_block.conv1 = nn.Conv2d(
                stem_out_channels,
                block_channels,
                kernel_size=3,
                stride=first_block.stride,
                padding=1,
                bias=False,
            )
            first_block.downsample = nn.Sequential(
                nn.Conv2d(
                    stem_out_channels,
                    block_channels * first_block.expansion,
                    kernel_size=1,
                    stride=first_block.stride,
                    bias=False,
                ),
                nn.BatchNorm2d(block_channels * first_block.expansion),
            )
        if initial_pooling == "none":
            self.model.maxpool = nn.Identity()
        elif initial_pooling != "max":
            raise ValueError("initial_pooling must be 'none' or 'max'")
        if global_pooling == "avg":
            self.model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        elif global_pooling == "max":
            self.model.avgpool = nn.AdaptiveMaxPool2d((1, 1))
        else:
            raise ValueError("global_pooling must be 'avg' or 'max'")
        classifier_features = self.model.fc.in_features
        self.model.fc = nn.Linear(classifier_features, num_classes)
        self._initialize_weights(weight_initialization, classifier_initialization)

    def _initialize_weights(self, feature_strategy, classifier_strategy):
        valid = {
            "kaiming_normal", "kaiming_uniform", "xavier_uniform", "pytorch_default"
        }
        if feature_strategy not in valid or classifier_strategy not in valid:
            raise ValueError(
                "initialization strategies must be kaiming_normal, kaiming_uniform, "
                "xavier_uniform, or pytorch_default"
            )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                self._initialize_module(module, feature_strategy)
            elif isinstance(module, nn.Linear):
                self._initialize_module(module, classifier_strategy)
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    @staticmethod
    def _initialize_module(module, strategy):
        if strategy == "pytorch_default":
            return
        if strategy == "kaiming_normal":
            nn.init.kaiming_normal_(
                module.weight, mode="fan_out", nonlinearity="relu"
            )
        elif strategy == "kaiming_uniform":
            nn.init.kaiming_uniform_(
                module.weight, mode="fan_out", nonlinearity="relu"
            )
        else:
            nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)

    def forward(self, x):
        return self.model(x)
