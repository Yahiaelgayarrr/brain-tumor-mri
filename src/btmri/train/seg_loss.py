"""Segmentation losses (D-013; rubric step 6 at pixel level).

Tumor pixels are rare, so plain pixel-wise BCE can look good by predicting mostly background. The Dice term scores the overlap
itself, which an all-background answer cannot fake; BCE keeps the gradients stable.

``dice_bce``: loss = (1 - w) · DiceLoss + w · BCEWithLogits, w = ``bce_weight``.
DiceLoss = smp binary Dice on logits, 1 - 2·Σ(p·y) / Σ(p + y), summed over the WHOLE batch (not per image), so an image with an
empty mask is a valid input: its false pixels still enlarge the denominator. If a whole batch has no tumor pixel, smp sets the
Dice term to 0 and only BCE acts.

``bce``: BCEWithLogits only (the P4.2 comparison arm).
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn

LOSSES = ("dice_bce", "bce")


class SegLoss(nn.Module):
    def __init__(self, name: str, bce_weight: float = 0.5):
        super().__init__()
        if name not in LOSSES:
            raise ValueError(f"loss.name must be one of {LOSSES}, got {name!r}")
        self.name, self.bce_weight = name, float(bce_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    @property
    def formula(self) -> str:
        if self.name == "bce":
            return "BCEWithLogits"
        return f"{1 - self.bce_weight:g}*smp.DiceLoss(binary, from_logits, batch-aggregated) + {self.bce_weight:g}*BCEWithLogits"

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, target)
        if self.name == "bce":
            return bce
        return (1.0 - self.bce_weight) * self.dice(logits, target) + self.bce_weight * bce
