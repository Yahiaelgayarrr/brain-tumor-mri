"""Classifier factory (D-010): timm backbones and the small CNN rung of the baseline ladder."""

from __future__ import annotations

import timm
import torch
from torch import nn

TIMM_MODELS = ("efficientnet_b0", "resnet50", "resnet18")
SMALL_CNN = "small_cnn"
MODEL_NAMES = (*TIMM_MODELS, SMALL_CNN)


class SmallCNN(nn.Module):
    """4 blocks of conv3x3-BN-ReLU-maxpool (32→64→128→256), global average pool, dropout, linear.

    Why: the rung between "linear model on pixels" and "ImageNet backbone": it shows how far a small network trained from scratch
    gets, so the value of depth and pretraining is visible in the ladder.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in widths:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            )
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(c_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits (batch, num_classes)."""
        return self.classifier(self.dropout(self.pool(self.features(x)).flatten(1)))


def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """Model with ``num_classes`` logits and ``dropout`` before the head. ``pretrained`` (ImageNet) is ignored by ``small_cnn``."""
    if name == SMALL_CNN:
        return SmallCNN(num_classes, dropout)
    if name not in TIMM_MODELS:
        raise ValueError(f"unknown model {name!r}; allowed: {MODEL_NAMES}")
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total and trainable parameter counts (reported so "smaller/faster model" in the selection rule is a number)."""
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
