"""PyTorch networks (training side only; serving uses their ONNX export)."""

from __future__ import annotations

import torch
from torch import nn


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Three double-convolution blocks (32-64-128 channels), global average pooling and a
    linear head: a from-scratch reference with roughly 0.29 M parameters."""

    def __init__(self, classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.head(self.features(x))
        return logits


def mobilenet_v3_small(classes: int, *, pretrained: bool = True) -> nn.Module:
    """MobileNetV3-Small with a new final layer. With ``pretrained`` the ImageNet weights are
    downloaded by torchvision (into ``$TORCH_HOME``) and checked against the hash embedded in
    their file name."""
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.models import mobilenet_v3_small as build

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model: nn.Module = build(weights=weights)
    head = model.classifier
    assert isinstance(head, nn.Sequential)
    last = head[-1]
    assert isinstance(last, nn.Linear)
    head[-1] = nn.Linear(last.in_features, classes)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
