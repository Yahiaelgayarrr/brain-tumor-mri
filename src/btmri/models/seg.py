"""Model B: U-Net with a ResNet34 encoder (D-013), one output logit per pixel (tumor vs not)."""

from __future__ import annotations

import segmentation_models_pytorch as smp
from torch import nn


def build_unet(model_cfg: dict, pretrained: bool = True) -> nn.Module:
    """``pretrained=False`` when a saved checkpoint is about to be loaded (no download, same architecture)."""
    if model_cfg["name"] != "unet":
        raise ValueError(f"only the D-013 U-Net is supported, got {model_cfg['name']!r}")
    return smp.Unet(
        encoder_name=model_cfg["encoder"],
        encoder_weights=model_cfg["encoder_weights"] if pretrained else None,
        in_channels=int(model_cfg["in_channels"]),
        classes=int(model_cfg["classes"]),
    )
